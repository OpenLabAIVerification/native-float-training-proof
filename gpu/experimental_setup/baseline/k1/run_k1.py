"""CLI runner for K1 recipe fidelity study and scoreboard updates.

Author: Deepak Buddha
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

try:
    from .config import (
        K1_ARMS,
        KILL_THRESHOLD_REL_VAL_LOSS,
        K1ArmConfig,
        ModelConfig,
        get_arm_config,
        get_model_config,
    )
    from .data import BinTokenDataset, SyntheticTokenDataset
    from .exact_ops import ExactFP32AdamW, StepTelemetry
    from .model import LlamaModel
except ImportError:
    from config import (
        K1_ARMS,
        KILL_THRESHOLD_REL_VAL_LOSS,
        K1ArmConfig,
        ModelConfig,
        get_arm_config,
        get_model_config,
    )
    from data import BinTokenDataset, SyntheticTokenDataset
    from exact_ops import ExactFP32AdamW, StepTelemetry
    from model import LlamaModel


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def evaluate_val_loss(
    model: LlamaModel,
    dataset: Any,
    device: torch.device,
    max_batches: int,
) -> float:
    model.eval()
    n_batches = min(max_batches, max(1, int(dataset.num_val_steps)))
    losses: List[float] = []
    for bi in range(n_batches):
        x, y, mask = dataset.get_val_batch(bi, device)
        _, loss = model(x, targets=y, target_mask=mask, telemetry=None)
        assert loss is not None
        losses.append(float(loss.item()))
    model.train()
    return float(sum(losses) / len(losses))


def run_single_arm_seed(
    shape_cfg: ModelConfig,
    arm_cfg: K1ArmConfig,
    seed: int,
    steps: int,
    dataset: Any,
    device: torch.device,
    ozaki_mode: str = "fast_f64",
    eval_every: int = 50,
    val_batches: int = 12,
    log_every: int = 10,
) -> Dict[str, Any]:
    """Run one deterministic (shape, arm, seed) training trajectory."""
    set_deterministic_seed(seed)
    model = LlamaModel(shape_cfg, arm_cfg, ozaki_mode=ozaki_mode).to(device)
    opt = ExactFP32AdamW(
        model,
        lr=arm_cfg.optim.lr,
        betas=arm_cfg.optim.betas,
        eps=arm_cfg.optim.eps,
        weight_decay=arm_cfg.optim.weight_decay,
        grad_clip=arm_cfg.optim.grad_clip,
    )

    t0 = time.perf_counter()
    init_val_loss = evaluate_val_loss(model, dataset, device, val_batches)
    val_history: List[Dict[str, Any]] = [
        {"step": 0, "val_loss": init_val_loss}
    ]
    step_history: List[Dict[str, Any]] = []
    all_finite = math.isfinite(init_val_loss)
    min_val_loss = init_val_loss
    peak_swiglu = 0.0
    peak_spread = 0
    total_spread_over_13 = 0
    total_clip_events = 0
    total_sat = 0

    for step in range(1, steps + 1):
        opt.zero_grad()
        telem = StepTelemetry()
        x, y, mask = dataset.get_train_batch(step - 1, device)
        _, loss = model(x, targets=y, target_mask=mask, telemetry=telem)
        assert loss is not None
        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            all_finite = False
        loss.backward()
        opt.step(telemetry=telem)

        peak_swiglu = max(peak_swiglu, telem.max_swiglu)
        peak_spread = max(peak_spread, telem.max_scale_spread_binades)
        total_spread_over_13 += telem.spread_over_13_events
        total_clip_events += 1 if telem.clip_fired else 0
        total_sat += telem.total_saturation()

        rec = {"step": step, "train_loss": loss_val}
        rec.update(telem.to_dict())
        step_history.append(rec)

        if (eval_every > 0 and step % eval_every == 0) or step == steps:
            vloss = evaluate_val_loss(model, dataset, device, val_batches)
            if not math.isfinite(vloss):
                all_finite = False
            min_val_loss = min(min_val_loss, vloss)
            val_history.append({"step": step, "val_loss": vloss})

        if log_every > 0 and (step == 1 or step % log_every == 0 or step == steps):
            print(
                f"[{arm_cfg.arm_id} s={seed}] step {step}/{steps} "
                f"loss={loss_val:.4f} gnorm={telem.grad_norm:.3f} "
                f"swiglu={telem.max_swiglu:.2f} "
                f"spread={telem.max_scale_spread_binades} "
                f"sat={telem.total_saturation()}"
            )

    wall_sec = time.perf_counter() - t0
    final_val_loss = float(val_history[-1]["val_loss"])
    final_train_loss = float(step_history[-1]["train_loss"])
    total_tokens = steps * shape_cfg.tokens_per_step
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{shape_cfg.name}_{arm_cfg.arm_id}_seed{seed}_s{steps}_{ts}"

    return {
        "run_id": run_id,
        "author": "Deepak Buddha",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "shape": shape_cfg.name,
        "arm_id": arm_cfg.arm_id,
        "arm_title": arm_cfg.title,
        "arm_description": arm_cfg.description,
        "seed": seed,
        "device": str(device),
        "ozaki_mode": ozaki_mode,
        "data_source": dataset.source_name,
        "data_sha256": dataset.data_sha256,
        "steps": steps,
        "tokens_per_step": shape_cfg.tokens_per_step,
        "total_tokens": total_tokens,
        "exact_param_count": shape_cfg.exact_param_count(),
        "hyperparams": {
            "lr": arm_cfg.optim.lr,
            "betas": list(arm_cfg.optim.betas),
            "eps": arm_cfg.optim.eps,
            "weight_decay": arm_cfg.optim.weight_decay,
            "grad_clip": arm_cfg.optim.grad_clip,
        },
        "all_finite": all_finite,
        "init_val_loss": init_val_loss,
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "min_val_loss": min_val_loss,
        "wall_time_sec": wall_sec,
        "tokens_per_sec": total_tokens / max(wall_sec, 1e-9),
        "peak_max_swiglu": peak_swiglu,
        "peak_scale_spread_binades": peak_spread,
        "total_spread_over_13_events": total_spread_over_13,
        "total_clip_events": total_clip_events,
        "total_saturation_events": total_sat,
        "val_history": val_history,
        "step_history": step_history,
    }


def update_scoreboard(
    results_dir: Path,
    run_summary: Dict[str, Any],
    kill_threshold: float = KILL_THRESHOLD_REL_VAL_LOSS,
) -> Dict[str, Any]:
    """Merge a completed run into k1/results/scoreboard.json."""
    sb_path = results_dir / "scoreboard.json"
    if sb_path.exists():
        sb = json.loads(sb_path.read_text(encoding="utf-8"))
    else:
        sb = {
            "author": "Deepak Buddha",
            "kill_threshold_rel_val_loss": kill_threshold,
            "runs": {},
            "arms": {},
        }

    sb["updated_utc"] = datetime.now(timezone.utc).isoformat()
    sb["kill_threshold_rel_val_loss"] = kill_threshold

    run_key = (
        f"{run_summary['shape']}::{run_summary['arm_id']}::"
        f"seed{run_summary['seed']}"
    )
    sb["runs"][run_key] = {
        "run_id": run_summary["run_id"],
        "shape": run_summary["shape"],
        "arm_id": run_summary["arm_id"],
        "arm_title": run_summary["arm_title"],
        "seed": run_summary["seed"],
        "steps": run_summary["steps"],
        "tokens_per_step": run_summary["tokens_per_step"],
        "total_tokens": run_summary["total_tokens"],
        "all_finite": run_summary["all_finite"],
        "init_val_loss": run_summary["init_val_loss"],
        "final_train_loss": run_summary["final_train_loss"],
        "final_val_loss": run_summary["final_val_loss"],
        "min_val_loss": run_summary["min_val_loss"],
        "wall_time_sec": run_summary["wall_time_sec"],
        "peak_max_swiglu": run_summary["peak_max_swiglu"],
        "peak_scale_spread_binades": run_summary["peak_scale_spread_binades"],
        "total_spread_over_13_events": run_summary[
            "total_spread_over_13_events"
        ],
        "total_clip_events": run_summary["total_clip_events"],
        "total_saturation_events": run_summary["total_saturation_events"],
        "data_sha256": run_summary["data_sha256"],
        "timestamp_utc": run_summary["timestamp_utc"],
    }

    # Recompute per-(shape, arm) aggregates and kill verdicts against K1-0.
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for entry in sb["runs"].values():
        gkey = f"{entry['shape']}::{entry['arm_id']}"
        grouped.setdefault(gkey, []).append(entry)

    baselines: Dict[str, float] = {}
    for gkey, items in grouped.items():
        shape_name, arm_id = gkey.split("::", 1)
        if arm_id == "K1-0":
            vals = [
                x["final_val_loss"]
                for x in items
                if x.get("all_finite", False)
            ]
            if vals:
                baselines[shape_name] = float(statistics.mean(vals))

    arms_agg: Dict[str, Dict[str, Any]] = {}
    for gkey, items in sorted(grouped.items()):
        shape_name, arm_id = gkey.split("::", 1)
        vals = [x["final_val_loss"] for x in items]
        finite_all = all(x.get("all_finite", False) for x in items)
        mean_val = float(statistics.mean(vals))
        std_val = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
        base = baselines.get(shape_name)
        delta_pct: Optional[float] = None
        if not finite_all:
            status = "KILL"
        elif arm_id == "K1-0":
            delta_pct = 0.0
            status = "BASELINE"
        elif base is None or base <= 0.0:
            status = "PENDING_BASELINE"
        else:
            rel = (mean_val - base) / base
            delta_pct = 100.0 * rel
            status = "KILL" if rel > kill_threshold else "PASS"

        arms_agg[gkey] = {
            "shape": shape_name,
            "arm_id": arm_id,
            "arm_title": items[-1]["arm_title"],
            "n_seeds": len(items),
            "seeds": sorted(int(x["seed"]) for x in items),
            "all_finite": finite_all,
            "mean_final_val_loss": mean_val,
            "std_final_val_loss": std_val,
            "delta_vs_k1_0_pct": delta_pct,
            "kill_status": status,
            "peak_max_swiglu": max(x["peak_max_swiglu"] for x in items),
            "peak_scale_spread_binades": max(
                x["peak_scale_spread_binades"] for x in items
            ),
            "total_clip_events": sum(x["total_clip_events"] for x in items),
            "total_saturation_events": sum(
                x["total_saturation_events"] for x in items
            ),
        }

    sb["arms"] = arms_agg
    results_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = sb_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(sb, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(sb_path)
    return sb


def build_dataset(
    data_arg: str,
    shape_cfg: ModelConfig,
    steps: int,
    val_batches: int,
) -> Any:
    if data_arg == "synthetic":
        return SyntheticTokenDataset(
            vocab_size=shape_cfg.vocab_size,
            ctx_len=shape_cfg.ctx_len,
            batch_size=shape_cfg.batch_size,
            num_train_steps=max(steps, 4),
            num_val_steps=max(val_batches, 2),
        )
    return BinTokenDataset(
        data_dir=data_arg,
        ctx_len=shape_cfg.ctx_len,
        batch_size=shape_cfg.batch_size,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run K1 recipe fidelity arms and update scoreboard."
    )
    parser.add_argument(
        "--arm",
        nargs="+",
        default=None,
        help="One or more arm ids (K1-0..K1-6).",
    )
    parser.add_argument(
        "--all-arms",
        action="store_true",
        help="Run all 7 arms K1-0..K1-6.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
        help="Random seeds (e.g. --seeds 0 1 2).",
    )
    parser.add_argument(
        "--shape",
        type=str,
        default="t0_smoke",
        help="Model shape: nano8m, t0_smoke, micro150m.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of training steps (default: 488 for nano8m, 4 for t0).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="synthetic",
        help="'synthetic' or path to TinyStories data directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto, cpu, or cuda.",
    )
    parser.add_argument(
        "--ozaki-mode",
        type=str,
        default="fast_f64",
        choices=["fast_f64", "ozaki_3limb"],
        help="Exact integer accumulation backend.",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
        help="Validation interval in steps.",
    )
    parser.add_argument(
        "--val-batches",
        type=int,
        default=12,
        help="Number of validation batches per eval.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Console log interval in steps.",
    )
    parser.add_argument(
        "--kill-threshold",
        type=float,
        default=KILL_THRESHOLD_REL_VAL_LOSS,
        help="Relative val loss increase vs K1-0 triggering KILL (0.02 = 2%).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results"),
        help="Directory for run JSON files and scoreboard.json.",
    )
    args = parser.parse_args(argv)

    if args.all_arms:
        arm_ids = list(K1_ARMS.keys())
    elif args.arm:
        arm_ids = [get_arm_config(a).arm_id for a in args.arm]
    else:
        arm_ids = ["K1-0", "K1-1"]

    shape_cfg = get_model_config(args.shape)
    if args.steps is not None:
        steps = args.steps
    elif shape_cfg.name == "llama_nano_8m":
        steps = 488
    else:
        steps = 4

    device = resolve_device(args.device)
    dataset = build_dataset(args.data, shape_cfg, steps, args.val_batches)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    for arm_id in arm_ids:
        arm_cfg = get_arm_config(arm_id)
        for seed in args.seeds:
            summary = run_single_arm_seed(
                shape_cfg=shape_cfg,
                arm_cfg=arm_cfg,
                seed=seed,
                steps=steps,
                dataset=dataset,
                device=device,
                ozaki_mode=args.ozaki_mode,
                eval_every=args.eval_every,
                val_batches=args.val_batches,
                log_every=args.log_every,
            )
            out_path = results_dir / f"{summary['run_id']}.json"
            out_path.write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            sb = update_scoreboard(
                results_dir, summary, kill_threshold=args.kill_threshold
            )
            gkey = f"{shape_cfg.name}::{arm_id}"
            agg = sb["arms"][gkey]
            print(
                f"SAVED {out_path.name} | val={summary['final_val_loss']:.4f} "
                f"| status={agg['kill_status']} "
                f"| delta={agg['delta_vs_k1_0_pct']}"
            )


if __name__ == "__main__":
    main()
