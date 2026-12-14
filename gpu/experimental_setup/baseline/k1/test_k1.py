"""Unit and positive-control tests for the K1 suite.

Author: Deepak Buddha
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

K1_DIR = Path(__file__).resolve().parent
if str(K1_DIR.parent) not in sys.path:
    sys.path.insert(0, str(K1_DIR.parent))

from k1 import b3_core_emul as b3  # noqa: E402
from k1 import run_k1_8 as rk18  # noqa: E402
from k1.config import (  # noqa: E402
    K1_ARMS,
    LLAMA_3_2_1B,
    LLAMA_MICRO_150M,
    LLAMA_NANO_8M,
    T0_SMOKE,
)
from k1.data import SyntheticTokenDataset  # noqa: E402
from k1.exact_ops import (  # noqa: E402
    E4M3_MAX,
    E4M3_MAX_INT,
    OZAKI_MAX_K,
    ExactFP32AdamW,
    StepTelemetry,
    _E4M3_MIDPOINTS,
    _E4M3_NONNEG_INTS,
    _E4M3_NONNEG_VALS,
    build_decay_mask,
    compute_pow2_scale_exp,
    exact_fp32_global_clip,
    exact_quant_matmul,
    fwht,
    ozaki_exact_matmul,
    public_beta_pow,
    quantize_e4m3fn,
    quantize_e4m3fn_scalar,
    quantize_r1_int8,
    split_ozaki_3limbs,
)
from k1.model import LlamaModel, _QuantAttentionCoreFn  # noqa: E402
from k1.run_k1 import (  # noqa: E402
    main as run_k1_main,
    set_deterministic_seed,
)


class TestModelParamCounts(unittest.TestCase):
    def test_exact_formula_counts(self) -> None:
        self.assertEqual(LLAMA_NANO_8M.exact_param_count(), 8_655_104)
        self.assertAlmostEqual(
            LLAMA_NANO_8M.exact_param_count() / 1e6, 8.66, places=2
        )
        self.assertAlmostEqual(
            LLAMA_NANO_8M.head_gemm_share(), 0.121212, places=4
        )
        self.assertEqual(LLAMA_MICRO_150M.exact_param_count(), 149_447_424)
        self.assertEqual(LLAMA_3_2_1B.exact_param_count(), 1_235_814_400)
        self.assertEqual(T0_SMOKE.exact_param_count(), 557_696)

    def test_instantiated_models_match_formula(self) -> None:
        for cfg in (T0_SMOKE, LLAMA_NANO_8M):
            model = LlamaModel(cfg, K1_ARMS["K1-0"])
            actual = sum(p.numel() for p in model.parameters())
            self.assertEqual(actual, cfg.exact_param_count())
            self.assertIs(model.tok_emb.weight, model.lm_head_weight)


class TestE4M3FNExact(unittest.TestCase):
    def test_codebook_geometry(self) -> None:
        self.assertEqual(len(_E4M3_NONNEG_VALS), 127)
        self.assertEqual(_E4M3_NONNEG_VALS[0], 0.0)
        self.assertEqual(_E4M3_NONNEG_VALS[1], 2.0 ** -9)
        self.assertEqual(_E4M3_NONNEG_VALS[-1], 448.0)
        self.assertEqual(_E4M3_NONNEG_INTS[-1], E4M3_MAX_INT)

    def test_exact_codebook_identity(self) -> None:
        full = [-v for v in reversed(_E4M3_NONNEG_VALS)] + _E4M3_NONNEG_VALS
        t = torch.tensor(full, dtype=torch.float32)
        qv, qi, sat = quantize_e4m3fn(t)
        self.assertEqual(sat, 0)
        self.assertTrue(torch.equal(qv, t))
        expected_i = [
            -q for q in reversed(_E4M3_NONNEG_INTS)
        ] + _E4M3_NONNEG_INTS
        self.assertEqual(qi.tolist(), expected_i)

    def test_rne_tie_to_even_all_midpoints(self) -> None:
        test_vals = []
        for mid in _E4M3_MIDPOINTS:
            test_vals.extend([mid, -mid])
        # Include subnormal and binade boundaries +/- tiny offsets.
        test_vals.extend(
            [
                2.0 ** -10,
                -(2.0 ** -10),
                2.0 ** -10 + 2.0 ** -20,
                7.5 * (2.0 ** -9),
                -7.5 * (2.0 ** -9),
                432.0,
                -432.0,
                448.0,
                -448.0,
                448.001,
                -1000.0,
                -0.0,
                0.0,
            ]
        )
        t = torch.tensor(test_vals, dtype=torch.float64)
        qv, qi, sat = quantize_e4m3fn(t)
        expected_sat = 0
        for idx, x in enumerate(test_vals):
            ov, oi, osat = quantize_e4m3fn_scalar(x)
            expected_sat += 1 if osat else 0
            self.assertEqual(float(qv[idx].item()), ov)
            self.assertEqual(int(qi[idx].item()), oi)
            if x == 0.0:
                self.assertEqual(
                    math.copysign(1.0, float(qv[idx].item())),
                    math.copysign(1.0, x),
                )
        self.assertEqual(sat, expected_sat)
        self.assertEqual(sat, 2)

    def test_matches_pytorch_float8_in_range(self) -> None:
        g = torch.Generator().manual_seed(42)
        x = (torch.rand(4096, generator=g) - 0.5) * 1000.0
        qv, _, sat = quantize_e4m3fn(x)
        self.assertGreater(sat, 0)
        ref = torch.clamp(x, -E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()
        self.assertTrue(torch.equal(qv, ref))


class TestOzakiAndR1(unittest.TestCase):
    def test_three_limb_reconstruction_exhaustive(self) -> None:
        vals = [
            -q for q in reversed(_E4M3_NONNEG_INTS)
        ] + _E4M3_NONNEG_INTS + [-229376, -128, -1, 0, 1, 127, 229376]
        t = torch.tensor(vals, dtype=torch.int64)
        l0, l1, l2 = split_ozaki_3limbs(t)
        for limb in (l0, l1, l2):
            self.assertEqual(limb.dtype, torch.int8)
        recon = (
            l0.to(torch.int64)
            + 256 * l1.to(torch.int64)
            + 65536 * l2.to(torch.int64)
        )
        self.assertTrue(torch.equal(recon, t))

    def test_ozaki_3limb_matches_fast_f64_and_int64_ref(self) -> None:
        g = torch.Generator().manual_seed(7)
        for k_dim in (1, 64, 128, 256):
            a = torch.randint(
                -E4M3_MAX_INT,
                E4M3_MAX_INT + 1,
                (16, k_dim),
                generator=g,
                dtype=torch.int64,
            )
            b = torch.randint(
                -E4M3_MAX_INT,
                E4M3_MAX_INT + 1,
                (12, k_dim),
                generator=g,
                dtype=torch.int64,
            )
            # Inject worst-case corners.
            a[0, :] = E4M3_MAX_INT
            b[0, :] = -E4M3_MAX_INT
            a[1, :] = -E4M3_MAX_INT
            b[1, :] = -E4M3_MAX_INT

            c_3limb = ozaki_exact_matmul(a, b, mode="ozaki_3limb")
            c_fast = ozaki_exact_matmul(a, b, mode="fast_f64")
            c_ref = (a.unsqueeze(1) * b.unsqueeze(0)).sum(dim=-1)
            self.assertTrue(torch.equal(c_3limb, c_ref))
            self.assertTrue(torch.equal(c_fast, c_ref))

    def test_positive_control_k_too_large(self) -> None:
        a = torch.zeros((1, OZAKI_MAX_K), dtype=torch.int64)
        b = torch.zeros((1, OZAKI_MAX_K), dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "OZAKI_K_TOO_LARGE"):
            ozaki_exact_matmul(a, b, mode="fast_f64")
        with self.assertRaisesRegex(ValueError, "OZAKI_K_TOO_LARGE"):
            ozaki_exact_matmul(a, b, mode="ozaki_3limb")

    def test_positive_control_62bit_budget_exceeded(self) -> None:
        # 100,000 * (127 * 65536)^2 > 2^62 while K < 2^17 and limbs fit int8.
        val = 127 * 65536
        a = torch.full((1, 100_000), val, dtype=torch.int64)
        b = torch.full((1, 100_000), val, dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "OZAKI_62BIT_BUDGET_EXCEEDED"):
            ozaki_exact_matmul(a, b, mode="ozaki_3limb")

    def test_positive_control_scale_spread_budget(self) -> None:
        a = torch.ones((4, 256), dtype=torch.float32)
        b = torch.ones((4, 256), dtype=torch.float32)
        # Create a 20-binade spread between block 0 and block 1 along K.
        a[:, :128] = 1.0
        a[:, 128:] = 2.0 ** -20
        telem = StepTelemetry()
        _ = exact_quant_matmul(
            a,
            b,
            fmt="e4m3",
            scale_geometry="tile",
            scale_rule="online_max_abs",
            tile_size=128,
            a_block_rows=1,
            b_block_rows=1,
            telemetry=telem,
        )
        self.assertGreaterEqual(telem.max_scale_spread_binades, 20)
        self.assertGreater(telem.spread_over_13_events, 0)
        with self.assertRaisesRegex(
            ValueError, "SCALE_SPREAD_EXCEEDS_62BIT_BUDGET"
        ):
            exact_quant_matmul(
                a,
                b,
                fmt="e4m3",
                scale_geometry="tile",
                scale_rule="online_max_abs",
                tile_size=128,
                a_block_rows=1,
                b_block_rows=1,
                strict_spread_budget=True,
            )

    def test_r1_int8_exact_quantizer(self) -> None:
        g = torch.Generator().manual_seed(9)
        x = torch.randn((8, 64), generator=g)
        exp, _ = compute_pow2_scale_exp(x.abs().amax(dim=-1, keepdim=True), 127)
        q, sat = quantize_r1_int8(x, exp)
        self.assertEqual(sat, 0)
        self.assertLessEqual(int(q.abs().max().item()), 127)
        # Positive control: tiny static scale triggers saturation.
        _, sat_small = quantize_r1_int8(
            x * 100.0, torch.full_like(exp, -10)
        )
        self.assertGreater(sat_small, 0)


class TestHadamardAndAttention(unittest.TestCase):
    def test_fwht_orthogonality_and_involution(self) -> None:
        g = torch.Generator().manual_seed(11)
        for dim in (16, 64, 128):
            q = torch.randn((4, 8, dim), generator=g)
            k = torch.randn((4, 8, dim), generator=g)
            hq = fwht(q)
            hk = fwht(k)
            self.assertLess(
                float((fwht(hq) - q).abs().max().item()), 1e-5
            )
            dot_orig = (q * k).sum(dim=-1)
            dot_rot = (hq * hk).sum(dim=-1)
            self.assertLess(
                float((dot_orig - dot_rot).abs().max().item()), 1e-4
            )
        with self.assertRaises(ValueError):
            fwht(torch.randn((2, 6)))

    def test_custom_attention_backward_matches_autograd(self) -> None:
        g = torch.Generator().manual_seed(19)
        bsz, n_heads, seq_len, head_dim = 2, 2, 16, 64
        q0 = torch.randn((bsz, n_heads, seq_len, head_dim), generator=g)
        k0 = torch.randn((bsz, n_heads, seq_len, head_dim), generator=g)
        v0 = torch.randn((bsz, n_heads, seq_len, head_dim), generator=g)
        grad_out = torch.randn((bsz, n_heads, seq_len, head_dim), generator=g)

        # Reference FP32 autograd attention.
        q_ref = q0.clone().requires_grad_(True)
        k_ref = k0.clone().requires_grad_(True)
        v_ref = v0.clone().requires_grad_(True)
        scale = 1.0 / math.sqrt(float(head_dim))
        scores = torch.matmul(q_ref, k_ref.transpose(-1, -2)) * scale
        mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
        out_ref = torch.matmul(F.softmax(scores, dim=-1), v_ref)
        out_ref.backward(grad_out)

        # Custom K1-0 BF16 attention should closely match FP32 reference.
        q_c = q0.clone().requires_grad_(True)
        k_c = k0.clone().requires_grad_(True)
        v_c = v0.clone().requires_grad_(True)
        out_c = _QuantAttentionCoreFn.apply(
            q_c, k_c, v_c, K1_ARMS["K1-0"], bsz * seq_len, "fast_f64", None
        )
        out_c.backward(grad_out)

        self.assertLess(float((out_c - out_ref).abs().max().item()), 3e-2)
        self.assertLess(
            float((q_c.grad - q_ref.grad).abs().max().item()), 5e-2
        )
        self.assertLess(
            float((k_c.grad - k_ref.grad).abs().max().item()), 5e-2
        )
        self.assertLess(
            float((v_c.grad - v_ref.grad).abs().max().item()), 5e-2
        )

    def test_hadamard_attention_backward_matches_autograd(self) -> None:
        g = torch.Generator().manual_seed(23)
        bsz, n_heads, seq_len, head_dim = 1, 2, 16, 64
        q0 = torch.randn((bsz, n_heads, seq_len, head_dim), generator=g)
        k0 = torch.randn((bsz, n_heads, seq_len, head_dim), generator=g)
        v0 = torch.randn((bsz, n_heads, seq_len, head_dim), generator=g)
        grad_out = torch.randn((bsz, n_heads, seq_len, head_dim), generator=g)

        q_ref = q0.clone().requires_grad_(True)
        k_ref = k0.clone().requires_grad_(True)
        v_ref = v0.clone().requires_grad_(True)
        scale = 1.0 / math.sqrt(float(head_dim))
        scores = torch.matmul(q_ref, k_ref.transpose(-1, -2)) * scale
        mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
        out_ref = torch.matmul(F.softmax(scores, dim=-1), v_ref)
        out_ref.backward(grad_out)

        # K1-3 rotates q and k via orthogonal fwht before E4M3 quantization.
        q_c = q0.clone().requires_grad_(True)
        k_c = k0.clone().requires_grad_(True)
        v_c = v0.clone().requires_grad_(True)
        out_c = _QuantAttentionCoreFn.apply(
            q_c, k_c, v_c, K1_ARMS["K1-3"], bsz * seq_len, "fast_f64", None
        )
        out_c.backward(grad_out)

        self.assertLess(float((out_c - out_ref).abs().max().item()), 0.25)
        self.assertLess(
            float((q_c.grad - q_ref.grad).abs().mean().item()), 0.1
        )
        self.assertLess(
            float((k_c.grad - k_ref.grad).abs().mean().item()), 0.1
        )
        self.assertLess(
            float((v_c.grad - v_ref.grad).abs().mean().item()), 0.1
        )

    def test_next_token_shift_and_target_mask(self) -> None:
        set_deterministic_seed(5)
        model = LlamaModel(T0_SMOKE, K1_ARMS["K1-0"])
        seq = torch.randint(0, T0_SMOKE.vocab_size, (2, 17), dtype=torch.long)
        mask = torch.ones((2, 17), dtype=torch.float32)
        mask[:, -4:] = 0.0

        with torch.no_grad():
            _, loss_shifted = model(
                seq, target_mask=mask, shift_labels=True
            )
            _, loss_explicit = model(
                seq[:, :-1], targets=seq[:, 1:], target_mask=mask[:, 1:]
            )
            assert loss_shifted is not None and loss_explicit is not None
            self.assertAlmostEqual(
                float(loss_shifted.item()),
                float(loss_explicit.item()),
                places=5,
            )

            # Corrupting masked target tokens must not change loss.
            targets_corrupt = seq[:, 1:].clone()
            targets_corrupt[:, -4:] = (targets_corrupt[:, -4:] + 7) % (
                T0_SMOKE.vocab_size
            )
            _, loss_masked = model(
                seq[:, :-1], targets=targets_corrupt, target_mask=mask[:, 1:]
            )
            assert loss_masked is not None
            self.assertEqual(
                float(loss_explicit.item()), float(loss_masked.item())
            )

            # Positive control: corrupting an unmasked token changes loss.
            targets_bad = seq[:, 1:].clone()
            targets_bad[:, 0] = (targets_bad[:, 0] + 1) % T0_SMOKE.vocab_size
            _, loss_bad = model(
                seq[:, :-1], targets=targets_bad, target_mask=mask[:, 1:]
            )
            assert loss_bad is not None
            self.assertNotEqual(
                float(loss_explicit.item()), float(loss_bad.item())
            )


class TestAdamWAndDecayMask(unittest.TestCase):
    def test_decay_mask_excludes_embed_and_norms(self) -> None:
        model = LlamaModel(T0_SMOKE, K1_ARMS["K1-0"])
        mask = build_decay_mask(model)
        self.assertFalse(mask["tok_emb.weight"])
        self.assertFalse(mask["final_norm.weight"])
        for i in range(T0_SMOKE.n_layers):
            self.assertFalse(mask[f"layers.{i}.attn_norm.weight"])
            self.assertFalse(mask[f"layers.{i}.ffn_norm.weight"])
            for proj in (
                "attn.wq.weight",
                "attn.wk.weight",
                "attn.wv.weight",
                "attn.wo.weight",
                "mlp.w_gate.weight",
                "mlp.w_up.weight",
                "mlp.w_down.weight",
            ):
                self.assertTrue(mask[f"layers.{i}.{proj}"])

    def test_global_clip_positive_control(self) -> None:
        p = torch.nn.Parameter(torch.zeros(4))
        p.grad = torch.tensor([3.0, 4.0, 0.0, 0.0], dtype=torch.float32)
        gnorm, fired = exact_fp32_global_clip([("p", p)], clip_norm=1.0)
        self.assertAlmostEqual(gnorm, 5.0, places=5)
        self.assertTrue(fired)
        post = float(torch.linalg.vector_norm(p.grad).item())
        self.assertAlmostEqual(post, 1.0, places=5)

        p.grad = torch.tensor([0.3, 0.4, 0.0, 0.0], dtype=torch.float32)
        gnorm2, fired2 = exact_fp32_global_clip([("p", p)], clip_norm=1.0)
        self.assertAlmostEqual(gnorm2, 0.5, places=5)
        self.assertFalse(fired2)

    def test_public_beta_pow_deterministic(self) -> None:
        b1_10 = public_beta_pow(0.9, 10)
        self.assertEqual(b1_10, public_beta_pow(0.9, 10))
        self.assertAlmostEqual(b1_10, 0.9 ** 10, places=6)
        with self.assertRaises(ValueError):
            public_beta_pow(0.9, 0)


class TestSevenArmSmoke(unittest.TestCase):
    def _run_steps(
        self, arm_id: str, seed: int, n_steps: int = 2, ozaki_mode: str = "fast_f64"
    ):
        set_deterministic_seed(seed)
        arm = K1_ARMS[arm_id]
        ds = SyntheticTokenDataset(
            vocab_size=T0_SMOKE.vocab_size,
            ctx_len=T0_SMOKE.ctx_len,
            batch_size=T0_SMOKE.batch_size,
            num_train_steps=4,
            num_val_steps=2,
            seed=1337,
        )
        device = torch.device("cpu")
        model = LlamaModel(T0_SMOKE, arm, ozaki_mode=ozaki_mode).to(device)
        opt = ExactFP32AdamW(
            model,
            lr=arm.optim.lr,
            betas=arm.optim.betas,
            eps=arm.optim.eps,
            weight_decay=arm.optim.weight_decay,
            grad_clip=arm.optim.grad_clip,
        )
        losses = []
        telems = []
        for step in range(n_steps):
            opt.zero_grad()
            telem = StepTelemetry()
            x, y, mask = ds.get_train_batch(step, device)
            _, loss = model(x, targets=y, target_mask=mask, telemetry=telem)
            assert loss is not None
            losses.append(float(loss.item()))
            loss.backward()
            opt.step(telemetry=telem)
            telems.append(telem)
        weights = [p.detach().clone() for p in model.parameters()]
        return losses, telems, weights

    def test_all_seven_arms_two_step_smoke_and_repeatability(self) -> None:
        self.assertEqual(len(K1_ARMS), 8)
        for arm_id in K1_ARMS:
            losses_a, telems_a, weights_a = self._run_steps(arm_id, seed=0)
            losses_b, _, weights_b = self._run_steps(arm_id, seed=0)

            self.assertEqual(losses_a, losses_b, msg=f"{arm_id} not repeatable")
            for w_a, w_b in zip(weights_a, weights_b):
                self.assertTrue(
                    torch.equal(w_a, w_b), msg=f"{arm_id} weights drifted"
                )
            for idx, (loss_v, tel) in enumerate(zip(losses_a, telems_a)):
                self.assertTrue(
                    math.isfinite(loss_v), msg=f"{arm_id} step {idx} non-finite"
                )
                self.assertGreater(tel.max_swiglu, 0.0, msg=f"{arm_id} swiglu")
                self.assertGreater(tel.grad_norm, 0.0, msg=f"{arm_id} gnorm")
                self.assertGreater(
                    tel.adamw_update_rms, 0.0, msg=f"{arm_id} update rms"
                )
                if arm_id == "K1-7":
                    self.assertLessEqual(tel.max_scale_spread_binades, 12)
                    self.assertEqual(tel.spread_over_13_events, 0)
                    self.assertEqual(sum(tel.saturation_counts.values()), 0)

    def test_clamped_max_abs_clears_strict_62bit_budget(self) -> None:
        a = torch.zeros((4, 256), dtype=torch.float32)
        b = torch.zeros((4, 256), dtype=torch.float32)
        a[:, :128] = 1e-12
        a[:, 128:] = 10.0
        b[:, :128] = 1e-12
        b[:, 128:] = 10.0
        with self.assertRaises(ValueError):
            exact_quant_matmul(
                a, b, fmt="e4m3", scale_geometry="tile",
                scale_rule="online_max_abs", strict_spread_budget=True,
            )
        tel = StepTelemetry()
        out = exact_quant_matmul(
            a, b, fmt="e4m3", scale_geometry="tile",
            scale_rule="clamped_max_abs", strict_spread_budget=True,
            telemetry=tel,
        )
        self.assertTrue(torch.isfinite(out).all())
        self.assertLessEqual(tel.max_scale_spread_binades, 12)
        self.assertEqual(tel.spread_over_13_events, 0)
        self.assertEqual(sum(tel.saturation_counts.values()), 0)

    def test_k1_1_ozaki_3limb_matches_fast_f64_bit_exact(self) -> None:
        losses_fast, _, weights_fast = self._run_steps(
            "K1-1", seed=3, n_steps=1, ozaki_mode="fast_f64"
        )
        losses_3l, _, weights_3l = self._run_steps(
            "K1-1", seed=3, n_steps=1, ozaki_mode="ozaki_3limb"
        )
        self.assertEqual(losses_fast, losses_3l)
        for w_f, w_3 in zip(weights_fast, weights_3l):
            self.assertTrue(torch.equal(w_f, w_3))

    def test_cli_runner_writes_run_and_scoreboard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_k1_main(
                [
                    "--arm",
                    "K1-0",
                    "K1-1",
                    "--seeds",
                    "0",
                    "--shape",
                    "t0_smoke",
                    "--steps",
                    "2",
                    "--data",
                    "synthetic",
                    "--device",
                    "cpu",
                    "--eval-every",
                    "2",
                    "--val-batches",
                    "1",
                    "--log-every",
                    "0",
                    "--results-dir",
                    tmpdir,
                ]
            )
            out_dir = Path(tmpdir)
            sb_path = out_dir / "scoreboard.json"
            self.assertTrue(sb_path.exists())
            sb = json.loads(sb_path.read_text(encoding="utf-8"))
            self.assertIn("t0_smoke::K1-0", sb["arms"])
            self.assertIn("t0_smoke::K1-1", sb["arms"])
            self.assertEqual(sb["arms"]["t0_smoke::K1-0"]["kill_status"], "BASELINE")
            self.assertIn(
                sb["arms"]["t0_smoke::K1-1"]["kill_status"], {"PASS", "KILL"}
            )


class TestK18V27Fixes(unittest.TestCase):
    def test_norm_qcap_62_minus_sh_fineweb_regime_and_parity(self) -> None:
        # Exact FineWeb L4.N1b regime: rowmax = 2^61 + 2^59 < 2^62.
        rowmax = (1 << 61) + (1 << 59)
        vec4 = [
            rowmax,
            -((1 << 61) + (1 << 58) - 12_345),
            (1 << 60) + (1 << 38),
            (1 << 60) + (1 << 39) + (1 << 38),
        ]
        n = torch.zeros((1, 1, 128, 4), dtype=torch.int64)
        n[0, 0, 0] = torch.tensor(vec4, dtype=torch.int64)
        e0 = torch.zeros((1, 1, 128), dtype=torch.int64)
        nz = torch.ones((1, 1, 128), dtype=torch.bool)

        (q23,), eb23, _ = b3.block_norm(
            [b3.Leg(n, e0, nz, "l2", 0, "N1b")], 23, "L4.N1b", None, recipe="v2.7"
        )
        self.assertEqual(int(eb23[0, 0]), 39)
        # Byte-exact parity with Rust v27_qcap_62_and_n9_n11_three_limb and CUDA.
        self.assertEqual(
            q23[0, 0, 0].tolist(), [5_242_880, -4_718_592, 2_097_152, 2_097_154]
        )

        # w_q = 22 (sh = 40) and lifted L3 at sh = 55, 59 also pass with 62 - sh.
        (q22,), eb22, _ = b3.block_norm(
            [b3.Leg(n, e0, nz, "l2", 0, "N1b")], 22, "L4.N1b", None, recipe="v2.7"
        )
        self.assertEqual(int(eb22[0, 0]), 40)
        self.assertEqual(int(q22[0, 0, 0, 0]), 2_621_440)

        for sh, want_q in ((55, 80), (59, 5)):
            nl = torch.zeros((1, 1, 128, 1), dtype=torch.int64)
            el = torch.zeros((1, 1, 128), dtype=torch.int64)
            nl[0, 0, 0, 0] = 1 << 23
            el[0, 0, 0] = sh
            nl[0, 0, 1, 0] = rowmax
            (ql,), ebl, _ = b3.block_norm(
                [b3.Leg(nl, el, nz, "l3", 0, "N9")], 23, "lifted", None, recipe="v2.7"
            )
            self.assertEqual(int(ebl[0, 0]), sh)
            self.assertEqual(int(ql[0, 0, 1, 0]), want_q)

    def test_norm_refuses_rowmax_ge_2p62(self) -> None:
        e0 = torch.zeros((1, 1, 128), dtype=torch.int64)
        nz = torch.ones((1, 1, 128), dtype=torch.bool)
        for bad in (1 << 62, (1 << 62) + 1):
            n = torch.zeros((1, 1, 128, 1), dtype=torch.int64)
            n[0, 0, 0, 0] = bad
            with self.assertRaisesRegex(ValueError, "BOUND_EXCEEDED"):
                b3.block_norm(
                    [b3.Leg(n, e0, nz, "l2", 0, "N1b")], 23, "over62", None, recipe="v2.7"
                )

    def test_n9_n10_n11_three_limb_sh52_no_lossy_flush(self) -> None:
        n = torch.zeros((1, 1, 128, 2), dtype=torch.int64)
        e_in = torch.zeros((1, 1, 128), dtype=torch.int64)
        nz = torch.ones((1, 1, 128), dtype=torch.bool)
        n[0, 0, 0, 0] = 1 << 23
        e_in[0, 0, 0] = 52
        n[0, 0, 1, 0] = 7 * (1 << 52)
        n[0, 0, 1, 1] = -(3 * (1 << 52) + (1 << 51) + 1)

        for site, wq in (("N9", 23), ("N10", 21), ("N11", 21)):
            n_site = n.clone()
            n_site[0, 0, 0, 0] = 1 << wq
            tel = b3.B3Telemetry()
            (q3,), eb3, _ = b3.block_norm(
                [b3.Leg(n_site, e_in, nz, "l3", 0, site)], wq, f"L0.{site}", tel, recipe="v2.7"
            )
            self.assertEqual(int(eb3[0, 0]), 52)
            self.assertEqual(q3[0, 0, 1].tolist(), [7, -4])
            self.assertEqual(tel.flush_lossy_rows, 0)

        # Contrast: 2-limb l2 flushes sh = 52 lossily to zero.
        tel2 = b3.B3Telemetry()
        (q2,), _, _ = b3.block_norm(
            [b3.Leg(n, e_in, nz, "l2", 0, "N9")], 23, "L0.N9", tel2, recipe="v2.7"
        )
        self.assertEqual(q2[0, 0, 1].tolist(), [0, 0])
        self.assertEqual(tel2.flush_lossy_rows, 1)

    def test_v27_backward_uses_l3_for_n9_n10_n11_and_uprange_2p39(self) -> None:
        set_deterministic_seed(11)
        cfg = T0_SMOKE
        cfg_1l = type(cfg)(
            name="tiny_1l", n_layers=1, d_model=128, n_heads=2, n_kv_heads=1,
            head_dim=64, d_ff=256, vocab_size=256, ctx_len=128, batch_size=1,
        )
        shape = b3.Shape.from_cfg(cfg_1l)
        model = LlamaModel(cfg_1l, K1_ARMS["K1-7"])
        params = dict(model.named_parameters())
        tables = b3.Tables(shape, torch.device("cpu"))
        x = torch.randint(0, 256, (1, 128), dtype=torch.int64)
        y = torch.randint(0, 256, (1, 128), dtype=torch.int64)
        em = torch.ones_like(y)
        em[:, -1] = 0

        with torch.no_grad():
            fw = b3.forward(params, shape, tables, x, y, em, b3.B3Telemetry(), recipe="v2.7")

        seen_modes: dict[str, list[str]] = {}
        orig_bn = b3.block_norm

        def spy_bn(legs, w_q, site, tel, recipe="v2.2"):
            seen_modes[site] = [lg.mode for lg in legs]
            return orig_bn(legs, w_q, site, tel, recipe=recipe)

        b3.block_norm = spy_bn
        try:
            with torch.no_grad():
                b3.backward(fw, shape, tables, b3.B3Telemetry(), recipe="v2.7")
        finally:
            b3.block_norm = orig_bn

        self.assertEqual(seen_modes["L0.N9"], ["l3"])
        self.assertEqual(seen_modes["L0.N10"], ["l3"])
        self.assertEqual(seen_modes["L0.N11"], ["l3"])

        # UpRange accepts [-2^39, 2^39) (incl. ~2^38.8) and refuses 2^39 / 2^39 + 1.
        self.assertEqual((b3.UP_INT_LO, b3.UP_INT_HI), (-(1 << 39), 1 << 39))
        saved_up = fw["layers"][0]["up_int"].clone()  # type: ignore[index]
        for good_val in (-(1 << 39), -478_150_656_000, 478_150_656_000, (1 << 39) - 1):
            up_ok = saved_up.clone()
            up_ok[0, 0] = good_val
            fw["layers"][0]["up_int"] = up_ok  # type: ignore[index]
            with torch.no_grad():
                b3.backward(fw, shape, tables, b3.B3Telemetry(), recipe="v2.7")
        for bad_val in (-(1 << 39) - 1, 1 << 39, (1 << 39) + 1):
            up_bad = saved_up.clone()
            up_bad[0, 0] = bad_val
            fw["layers"][0]["up_int"] = up_bad  # type: ignore[index]
            with self.assertRaisesRegex(ValueError, "UpRange"):
                with torch.no_grad():
                    b3.backward(fw, shape, tables, b3.B3Telemetry(), recipe="v2.7")
        fw["layers"][0]["up_int"] = saved_up  # type: ignore[index]

    def test_run_k1_8_v27_default_and_scoreboard_tag(self) -> None:
        self.assertIn("v2.7", rk18.RECIPES)
        self.assertEqual(rk18.spec_ref("v2.7"), rk18.SPEC_REF_V27)
        self.assertEqual(rk18.DEFAULT_RESULTS["v2.7"].name, "results_k1_8_v27")
        with self.assertRaises(SystemExit):
            rk18.check_results_dir("v2.7", Path("/tmp/results_k1_8_v26"))
        with self.assertRaises(SystemExit):
            rk18.check_results_dir("v2.7", Path("/tmp/results_k1_8"))
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy = {
                "run_id": "nano8m_K1-8_seed0_s1_test", "shape": "nano8m", "arm_id": "K1-8",
                "seed": 0, "steps": 1, "total_tokens": 256, "all_finite": True,
                "init_val_loss": 8.0, "final_train_loss": 7.5, "final_val_loss": 7.4,
                "min_val_loss": 7.4, "wall_time_sec": 1.0, "total_clip_events": 0,
                "data_sha256": "deadbeef", "device_name": "cpu", "recipe": "v2.7",
                "b3_totals": {
                    "cnt_q_eq_pos_qcap": 0, "cnt_gout_sh_gt_24": 0, "cnt_sum_ph_gt_2p24": 0,
                    "cnt_delta_b_at_min126": 0, "saturations": 0, "over13": 0,
                    "grad_n_violations": 0, "flush_lossy_rows": 0, "castin_subnormal": 0,
                    "peak_spread": 0, "max_grad_n_bits": 40, "max_grad_n": 1 << 39,
                    "max_grad_n_tensor": "tok_emb.weight", "limb_overflow": {},
                },
                "v26_summary": rk18.v26_summary([
                    {"step": 1, **rk18.v26_step_fields(b3.B3Telemetry(), 0)}
                ], 0),
            }
            sb = rk18.update_k18_scoreboard(Path(tmpdir), None, dummy, fresh=True)
            self.assertEqual(sb["arm"]["recipe"], "v2.7")
            self.assertEqual(sb["runs"]["nano8m::K1-8::seed0"]["recipe"], "v2.7")


if __name__ == "__main__":
    unittest.main(verbosity=2)
