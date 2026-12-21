#!/usr/bin/env python3
"""G-STDOUT-ALLOWLIST and G-RECIPE-DIFF lint for prover, chain and verifier logs.

Author: Deepak Buddha.

G-STDOUT-ALLOWLIST (D33): non-debug stdout may carry only public facts.
  Always refused: any key holding `out_token` or `argmax` (the argmax token or
  a fact derived from it), `pub_st_set` and other tensor-wide scale lists, a
  non-empty `response=[...]`, and an un-redacted secret (a seed, salt, pad,
  mask seed, key, weight, gradient or moment value). Refused unless
  --debug-metrics: `loss`, `ppl`, gradient norm, clip factor or clip event
  (D19: loss hidden; PLAN 16: clip events hidden). Every other `key=value`
  key must match the public allow-list (timings, sizes, counts, verdicts,
  commitments and digests, protocol words); an unknown key fails unless
  --warn-unknown, so a new key is reviewed before it ships.

G-RECIPE-DIFF (D33, D32): the run must declare its recipe and match PLAN.md
  section 8.5 (AdamW, lr 6e-4, betas 0.9 and 0.95, eps 1e-8, weight decay
  0.1, clip 1.0) and the Llama Nano 8M row of section 8.0 (8,192 tokens per
  step). The D32 DEV cuts (S = 256 tokens per step, frozen RMSNorm gains,
  tensor-wide scales) pass only as named cuts, never under --record. The
  design words must be the expected set (default 0xf9 and 0xb9) and no older
  one, and the AdamW counter STEP_T must run 1, 2, ... (from --start-step)
  in log order. A missing declaration is a FAIL.

Usage:
  tv_stdout_recipe_lint.py [options] LOG [LOG ...]
  tv_stdout_recipe_lint.py --self-test
Options: --debug-metrics, --warn-unknown, --record, --plan PLAN.md,
  --expect-designs 0xf9,0xb9, --start-step 1, --require k1,k2,...,
  --allow-key REGEX (repeatable), --skip-recipe, --skip-stdout, --json OUT.
Last line: TV_STDOUT_RECIPE_LINT PASS|FAIL ...; exit 0 only on PASS.
"""
import argparse
import json
import os
import re
import sys

BUILTIN_PLAN = {"lr": 6e-4, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "wd": 0.1, "clip": 1.0,
                "tokens_per_step": 8192, "gains": "trained", "scales": "tile"}
DEV_CUTS = {  # key: (DEV value test, ruling text)
    "tokens_per_step": (lambda v: v == 256, "D32 DEV cut: S=256 tokens per step (PLAN 8,192)"),
    "gains": (lambda v: v == "frozen", "D32 DEV cut: 17 RMSNorm gains frozen at 1.0 (PLAN: trained)"),
    "scales": (lambda v: v == "tensor_wide", "D32 DEV cut: tensor-wide scales [-9,126] (PLAN D12: tile [-126,126])"),
}
OLD_DESIGNS = {"0xf4", "0xf8", "0xb8"}
DEFAULT_REQUIRE = ("lr", "beta1", "beta2", "eps", "wd", "clip", "tokens_per_step", "gains", "scales", "designs",
                   "step_t")

KV_RE = re.compile(r"(?<![\w.\-])([A-Za-z_][A-Za-z0-9_.\-]*)=(\{[^}]*\}|\[[^\]]*\]|\"[^\"]*\"|\S+)")
REDACTED = re.compile(r"^(<redacted>|\[redacted\]|redacted|REDACTED|\*+|hidden|<hidden>|none|null|-)$")
HEX64 = re.compile(r"^(0x)?[0-9a-fA-F]{32,}$")

DENY_KEY = [
    (re.compile(r"out_token", re.I), "argmax token (out_token)"),
    (re.compile(r"argmax", re.I), "argmax-derived fact"),
    (re.compile(r"^pub_?st(_set|_list|_vals?|s)?$", re.I), "tensor-wide scale set (pub_st_set)"),
    (re.compile(r"^(st_vals|scale_list|scales_list|tensor_scales)$", re.I), "tensor-wide scale values"),
]
DEBUG_KEY = re.compile(r"^(loss|train_loss|eval_loss|step_loss|mean_loss|ce_loss|ppl|perplexity|grad_?norm|"
                       r"gnorm|global_norm|norm2|grad_?norm2|clip_coef|clip_factor|clip_event|clipped|"
                       r"[a-z0-9_]*_max_abs|[a-z0-9_]*_amax|s_t|pub_st_minus_a17|pub_st_eq_a17|max_n_bits|"
                       r"[wmv]_(changed|nonzero)|e4m3_code_changes|nonzero_codes_after|c_word)$", re.I)
COUNT_ONLY_KEY = re.compile(r"^(pub_st|pub_sts|rg|zc|pack|pack_chunk|a17|olin_resid|e1ft_runs|total|b3_wgrad_claims|"
                            r"floor_br14_blocks|optimizer_floor_br14_blocks|scatter_bridge|h6_handoff|head_norms|dlogits_a17_domain|"
                            r"head_tail|interlayer|ce_denom_rows|attention_denom_layers|vjp_frac_layers|"
                            r"attention_numerator_heads|dlogits_a17_scale_slices|layer_row_scales|mlp_up_layers|"
                            r"attention_prob_transposes|loss_numerator_rows|b3_forward_operands|b3_dgrad_gemms|b3_dgrad_model_claims|"
                            r"b2_silu_prime_layers|gnf_a17_openings|x0_frac_openings|masked_loss_row|operand_grids)$")
COUNT_VALUE = re.compile(r"^\d+(/\d+)?$")
SECRET_KEY = re.compile(r"^(seed|salt|secret|sk|key|pad|pads|mask_seed|prover_seed|leaf_salt|zk_seed|"
                        r"w|weights?|grads?|g|m|v|master|masters|moment[s12]?|amax|logits?|probs?|ce_probs|ce_denom|"
                        r"token_ids|tokens_secret)$", re.I)
SECRETISH_HEX_KEY = re.compile(r"(seed|salt|secret|pad|mask|privkey|sk_)", re.I)
PUBLIC_KEY = [re.compile(p) for p in (
    # timings, sizes, rates and counts
    r"(?i)^.*_(ms|s|sec|us|ns|mib|gib|kib|mb|gb|kb|bytes|b|pct|percent|rate|hz|w|c)$",
    r"(?i)^(wall|prove|verify|total|elapsed|time|bytes|size|proof_bytes|vram|peak_vram|rss|busy|nsys_busy)(_.*)?$",
    r"(?i)^(n|num|count|cnt|rows|cols|words|leaves|queries|kernels|insns|checks?|checks_ok|checks_bad|refused|"
    r"refusals|controls|mutants|pads_per_row|depth|layers|heads|kv_heads|d|d_?model|ffn|vocab|ctx|seq_len|"
    r"reps|rep|chunks?|tiles?|tensors?|params|atoms|gates|lookups|obligations|links|steps|kept|seeds?)(_.*)?$",
    r"(?i)^(n|num)_.*$", r"(?i)^.*_(count|cnt|n|rows|cols|words|len|bits|log|k|idx|id)$",
    # verdicts and states
    r"(?i)^(pass|fail|ok|bad|status|result|verdict|verified|refused_at|site|reason|exit|rc|mode|phase|stage|"
    r"label|tag|host|gpu|sku|device|driver|cuda|nvcc|build|profile|bin|binary|file|path|out|log|dir|lane)(_.*)?$",
    # commitments, digests and pins
    r"(?i)^.*(root|digest|sha256|sha|hash|commit|commitment|mr14|or14|br14|h_d|hd|pin|pins|tie|tvf8|tvk2).*$",
    # protocol and statement words
    r"(?i)^(design|stmt|stmt_dev|test_support|pcs_q|field|ext|rate_inv|queries|pow|pow_bits|statement|"
    r"recipe|lr|beta1|beta2|betas|eps|wd|weight_decay|clip|clip_norm|max_norm|S|tokens|tokens_per_step|"
    r"batch|batch_size|seq|step|step_t|STEP_T|adam_t|opt19_hyper|loss_mask|ce_n|gains|frozen_gains|scales|"
    r"tensor_wide_scales|dataset|dataset_root|dataset_root_hex|start|start_or14|expect.*|claim|claim_words|"
    r"conditions|conditions_open|cond|condition|banner|record|dev|response|e_G|e_g|w_unemb_frac|"
    r"eg_layout_words|work_fs|model|shape|arch|L|H|kv|vocab_?size|seed_policy|seed_counters|scrub.*|"
    r"zero_d2h|d2h_secret|d2h|secret_d2h|secret_buffers|privacy|zk|masked|waivers|routed|finals|views)$",
    r"(?i)^.*_(checks|records|verified|check|twin|twin_eq|twin_rows|eq|words|top_checks|sample_rows)$",
    r"(?i)^(t|cells|claims|launches|segs|tables|terms|trainable|batches|keep_steps|next_state|seal|secrets|"
    r"work_mode|debug_metrics|error|gains_frozen|gains_frozen_after|out_of_process_verify|params|tensors)$",
    r"^ZKML_[A-Z0-9_]+$", r"^RAYON_NUM_THREADS$", r"(?i)^(stmt|seal|mr14|or14|br14|batch|h_d)[0-9]+$",
    r"(?i)^(kind|why|layout|files|dims|statements|proofs_opened|opened_steps|handoff_obligations|ft_checked|"
    r"batches_distinct|fwd|bwd|rope|o_end|stmt_byte|ds_scales|final_rf_frac|emb_tie|archive)$",
)]

PLAN_LINE_RE = re.compile(r"AdamW, constant lr ([0-9.eE+-]+), betas ([0-9.]+) and ([0-9.]+), eps ([0-9.eE+-]+), "
                          r"weight decay ([0-9.]+).*?clip ([0-9.]+)")
PLAN_TOKENS_RE = re.compile(r"Llama Nano 8M[^\n]*?([0-9,]+) tokens per step")


def load_plan(path):
    plan = dict(BUILTIN_PLAN)
    if not path or not os.path.exists(path):
        return plan, "builtin (config not found)"
    if path.endswith(".json"):
        data = json.load(open(path, encoding="utf-8"))
        rc = data.get("recipe", {})
        betas = rc.get("betas", [plan["beta1"], plan["beta2"]])
        plan.update(
            lr=float(rc.get("lr", plan["lr"])),
            beta1=float(betas[0]),
            beta2=float(betas[1]),
            eps=float(rc.get("eps", plan["eps"])),
            wd=float(rc.get("weight_decay", plan["wd"])),
            clip=float(rc.get("grad_clip_max_norm", plan["clip"])),
            tokens_per_step=int(rc.get("plan_tokens_per_step", plan["tokens_per_step"])),
        )
        return plan, f"{path} (recipe config)"
    text = open(path, errors="replace").read()
    m = PLAN_LINE_RE.search(text)
    t = PLAN_TOKENS_RE.search(text)
    if not m or not t:
        return plan, "builtin (plan lines not parsed)"
    plan.update(lr=float(m.group(1)), beta1=float(m.group(2)), beta2=float(m.group(3)), eps=float(m.group(4)),
                wd=float(m.group(5)), clip=float(m.group(6)), tokens_per_step=int(t.group(1).replace(",", "")))
    return plan, f"{path} (plan hyperparameters)"


def is_debug_line(line):
    return bool(re.match(r"^\s*(\[DEBUG\]|DEBUG[: ]|#DEBUG)", line))


# ---------------------------------------------------------------- stdout lint
def lint_stdout(lines, debug_metrics, warn_unknown, extra_allow):
    denied, unknown, ntok = [], {}, 0
    allow = PUBLIC_KEY + [re.compile(x) for x in extra_allow]
    for ln, line in lines:
        if is_debug_line(line) and debug_metrics:
            continue
        low = line.lower()
        if re.search(r"\bargmax\b[^=\n]*\btoken\b\s*[:=]?\s*\d", low):
            denied.append((ln, "argmax", "argmax token in free text", line))
        for m in KV_RE.finditer(line):
            k, v = m.group(1), m.group(2)
            ntok += 1
            if COUNT_ONLY_KEY.match(k):
                if not COUNT_VALUE.match(v):
                    denied.append((ln, k, "count-only key with a non-count value", line))
                continue
            hit = next((why for rx, why in DENY_KEY if rx.search(k)), None)
            if hit:
                denied.append((ln, k, hit, line))
                continue
            if k == "response" and v.strip() not in ("[]", "\"\"", "none", "-"):
                denied.append((ln, k, "non-empty response (argmax tokens)", line))
                continue
            if k in ("scales", "scale") and not re.fullmatch(r"(tensor_wide|tile|tile_128|tile128|block)", v):
                denied.append((ln, k, "scale values printed", line))
                continue
            if k == "debug_metrics" and v.lower() in ("on", "1", "true", "yes") and not debug_metrics:
                denied.append((ln, k, "debug-metrics run linted without --debug-metrics", line))
                continue
            if DEBUG_KEY.match(k):
                if not debug_metrics:
                    denied.append((ln, k, "secret metric without --debug-metrics (D19)", line))
                continue
            if SECRET_KEY.match(k) or SECRETISH_HEX_KEY.search(k):
                if REDACTED.match(v):
                    continue
                if SECRET_KEY.match(k):
                    denied.append((ln, k, "un-redacted secret value", line))
                    continue
                if HEX64.match(v):
                    denied.append((ln, k, "un-redacted secret hex", line))
                    continue
            if not any(rx.match(k) for rx in allow):
                unknown.setdefault(k, (ln, line))
    ok = not denied and (warn_unknown or not unknown)
    return ok, denied, unknown, ntok


# ---------------------------------------------------------------- recipe lint
def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def extract_recipe(lines):
    """Every declared recipe value in log order: {key: [(line, value)]} plus designs and STEP_T."""
    got = {}

    def put(k, ln, v):
        got.setdefault(k, []).append((ln, v))
    for ln, line in lines:
        for m in re.finditer(r"\brecipe=(\S+)", line):
            r = m.group(1)
            mm = re.search(r"(?:^|,)lr=?([0-9.eE+-]+)", r)
            if mm:
                put("lr", ln, fnum(mm.group(1)))
            mm = re.search(r"(?:^|,)b=?([0-9.]+)/([0-9.]+)", r)
            if mm:
                put("beta1", ln, fnum(mm.group(1)))
                put("beta2", ln, fnum(mm.group(2)))
            for key, rx in (("wd", r"(?:^|,)wd=?([0-9.eE+-]+)"), ("eps", r"(?:^|,)eps=?([0-9.eE+-]+)"),
                            ("clip", r"(?:^|,)clip=?([0-9.eE+-]+)")):
                mm = re.search(rx, r)
                if mm:
                    put(key, ln, fnum(mm.group(1)))
        mm = re.search(r"\bgains=\d+\s+frozen\b", line)
        if mm:
            put("gains", ln, "frozen")
        for mm in re.finditer(r"\bbatch=\w+\[(\d+):(\d+)\]", line):
            put("tokens_per_step", ln, int(mm.group(2)) - int(mm.group(1)))
        for k, v in KV_RE.findall(line):
            md = re.search(r"_(0x[0-9a-fA-F]{2})$", k)
            if md:
                put("designs", ln, md.group(1).lower())
            if k == "lr":
                put("lr", ln, fnum(v))
            elif k in ("beta1", "beta2", "eps", "clip"):
                put(k, ln, fnum(v))
            elif k in ("wd", "weight_decay"):
                put("wd", ln, fnum(v))
            elif k in ("S", "tokens_per_step"):
                if v.isdigit():
                    put("tokens_per_step", ln, int(v))
            elif k == "frozen_gains":
                put("gains", ln, "frozen" if v.lower() not in ("0", "false", "no", "none") else "trained")
            elif k == "gains" and not v.isdigit():
                put("gains", ln, "frozen" if v.lower().startswith("frozen") else v.lower())
            elif k == "gains_frozen":
                mg = re.fullmatch(r"(\d+)/(\d+)", v)
                if mg and int(mg.group(2)) > 0:
                    put("gains", ln, "frozen" if mg.group(1) == mg.group(2) else "partly_frozen")
            elif k == "tensor_wide_scales":
                put("scales", ln, "tensor_wide" if v.lower() in ("1", "true", "yes") else "tile")
            elif k == "scales" and re.fullmatch(r"(tensor_wide|tile|tile_128|tile128)", v):
                put("scales", ln, "tensor_wide" if v == "tensor_wide" else "tile")
            elif k in ("design", "stmt") and re.fullmatch(r"0x[0-9a-fA-F]+", v):
                put("designs", ln, v.lower())
            elif k in ("STEP_T", "step_t", "adam_t") and v.isdigit():
                put("step_t", ln, int(v))
            elif k == "opt19_hyper":
                mm = re.fullmatch(r"t(\d+)", v)
                if mm:
                    put("step_t", ln, int(mm.group(1)))
    return got


def lint_recipe(lines, plan, expect_designs, start_step, require, record):
    got = extract_recipe(lines)
    rows, fail, ncut = [], False, 0

    def row(key, planv, runv, status, note=""):
        rows.append(f"RECIPE_DIFF key={key} plan={planv} run={runv} status={status}" + (f" ruling=\"{note}\"" if note else ""))
    for key in ("lr", "beta1", "beta2", "eps", "wd", "clip", "tokens_per_step", "gains", "scales"):
        vals = got.get(key, [])
        if not vals:
            if key in require:
                row(key, plan[key], "-", "MISSING")
                fail = True
            continue
        distinct = sorted({v for _, v in vals}, key=str)
        if len(distinct) > 1:
            row(key, plan[key], "|".join(str(x) for x in distinct), "INCONSISTENT")
            fail = True
            continue
        v = distinct[0]
        if isinstance(plan[key], float):
            same = v is not None and abs(v - plan[key]) <= 1e-12 * max(1.0, abs(plan[key]))
        else:
            same = v == plan[key]
        if same:
            row(key, plan[key], v, "MATCH")
        elif key in DEV_CUTS and DEV_CUTS[key][0](v):
            ncut += 1
            if record:
                row(key, plan[key], v, "DEV_CUT_REFUSED_FOR_RECORD", DEV_CUTS[key][1])
                fail = True
            else:
                row(key, plan[key], v, "DEV_CUT", DEV_CUTS[key][1])
        else:
            row(key, plan[key], v, "MISMATCH")
            fail = True
    des = [v for _, v in got.get("designs", [])]
    want = {d.lower() for d in expect_designs}
    if not des:
        if "designs" in require:
            row("designs", ",".join(sorted(want)), "-", "MISSING")
            fail = True
    else:
        seen = set(des)
        old = sorted(seen & OLD_DESIGNS)
        missing = sorted(want - seen)
        extra = sorted(seen - want)
        st = "MATCH" if not old and not missing and not extra else "MISMATCH"
        fail |= st != "MATCH"
        row("designs", ",".join(sorted(want)), ",".join(sorted(seen)), st,
            ("old design words " + ",".join(old)) if old else "")
    ts = [v for _, v in got.get("step_t", [])]
    if not ts:
        if "step_t" in require:
            row("step_t", f"{start_step},{start_step + 1},...", "-", "MISSING")
            fail = True
    else:
        seq = [t for i, t in enumerate(ts) if i == 0 or t != ts[i - 1]]
        good = seq == list(range(start_step, start_step + len(seq)))
        row("step_t", f"{start_step}..{start_step + len(seq) - 1}", ",".join(map(str, seq)),
            "MATCH" if good else "NOT_ADVANCING", "" if good else "AdamW counter must run 1, 2, ... (D34 dynamic STEP_T)")
        fail |= not good
    return not fail, rows, ncut


# ---------------------------------------------------------------- driver
def run(paths_or_text, a, plan, plan_src, out=print):
    lines = []
    for name, text in paths_or_text:
        for i, l in enumerate(text.splitlines(), 1):
            lines.append((f"{name}:{i}", l))
    require = set(a.require.split(",")) if a.require else set(DEFAULT_REQUIRE)
    res = {"plan_source": plan_src, "lines": len(lines)}
    ok = True
    out(f"PLAN_SOURCE {plan_src} lr={plan['lr']} betas={plan['beta1']}/{plan['beta2']} eps={plan['eps']} "
        f"wd={plan['wd']} clip={plan['clip']} tokens_per_step={plan['tokens_per_step']}")
    if not a.skip_stdout:
        s_ok, denied, unknown, ntok = lint_stdout(lines, a.debug_metrics, a.warn_unknown, a.allow_key)
        for ln, k, why, line in denied[:200]:
            out(f"STDOUT_DENY {ln} key={k} why=\"{why}\" line=\"{line.strip()[:160]}\"")
        for k, (ln, line) in sorted(unknown.items()):
            out(f"STDOUT_UNKNOWN_KEY {ln} key={k} line=\"{line.strip()[:160]}\"")
        out(f"G_STDOUT_ALLOWLIST {'PASS' if s_ok else 'FAIL'} lines={len(lines)} tokens={ntok} denied={len(denied)} "
            f"unknown_keys={len(unknown)} debug_metrics={int(a.debug_metrics)} warn_unknown={int(a.warn_unknown)}")
        ok &= s_ok
        res.update(stdout_ok=s_ok, denied=len(denied), unknown=sorted(unknown), tokens=ntok)
    if not a.skip_recipe:
        r_ok, rows, ncut = lint_recipe(lines, plan, a.expect_designs.split(","), a.start_step, require, a.record)
        for r in rows:
            out(r)
        out(f"G_RECIPE_DIFF {'PASS' if r_ok else 'FAIL'} rows={len(rows)} dev_cuts={ncut} record={int(a.record)}")
        ok &= r_ok
        res.update(recipe_ok=r_ok, recipe_rows=rows, dev_cuts=ncut)
    if not lines:
        ok = False
        out("LINT_FAIL no log line read")
    res["ok"] = ok
    return ok, res


def parser():
    ap = argparse.ArgumentParser(description="G-STDOUT-ALLOWLIST and G-RECIPE-DIFF lint")
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--debug-metrics", action="store_true")
    ap.add_argument("--warn-unknown", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument(
        "--plan",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "experimental_setup", "model_config.json"
        ),
    )
    ap.add_argument("--expect-designs", default="0xf9,0xb9")
    ap.add_argument("--start-step", type=int, default=1)
    ap.add_argument("--require", default="")
    ap.add_argument("--allow-key", action="append", default=[])
    ap.add_argument("--skip-recipe", action="store_true")
    ap.add_argument("--skip-stdout", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--self-test", "--selftest", dest="self_test", action="store_true")
    return ap


# ---------------------------------------------------------------- self-test
CLEAN = """\
[tv_f8_m2_prove] step=1 STEP_T=1 stmt=0xf9 design=0xb9 recipe=lr6e-4,b0.9/0.95,wd0.1,eps1e-8,clip1.0 S=256 frozen_gains=17 tensor_wide_scales=true
[tv_f8_m2_prove] step=1 mr14_in=6b2a9c0e5d4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f9a8b or14_out=00ff11ee22dd33cc44bb55aa66997788aabbccddeeff00112233445566778899 prove_ms=9530 peak_vram_mib=38193 proof_bytes=24620000 loss_mask=Full(255/256) response=[] seed=<redacted>
[tv_f8_m2_prove] step=2 STEP_T=2 stmt=0xf9 design=0xb9 recipe=lr6e-4,b0.9/0.95,wd0.1,eps1e-8,clip1.0 S=256 frozen_gains=17 tensor_wide_scales=true
[tv_m2_verify] VERIFIED steps=2 links=1 obligations=6 verify_ms=329 checks_ok=14 dataset_root=ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12cd34ef56ab12
"""


def selftest():
    plan = dict(BUILTIN_PLAN)
    ap = parser()
    sink = []

    def case(text, argv):
        a = ap.parse_args(argv)
        sink.clear()
        ok, res = run([("t", text)], a, plan, "builtin (self-test)", out=sink.append)
        return ok, "\n".join(sink)

    pos = [  # each must FAIL, and its output must name the rule
        ("out_token", CLEAN + "b8 out_token=4055\n", [], r"STDOUT_DENY .*key=out_token"),
        ("argmax_eq", CLEAN + "b8 cpu_argmax_eq_out_token=true\n", [], r"STDOUT_DENY .*key=cpu_argmax_eq_out_token"),
        ("pub_st_set", CLEAN + "opt19 pub_st_set={6, 10}\n", [], r"STDOUT_DENY .*key=pub_st_set"),
        ("loss_no_debug", CLEAN + "metrics loss=6.817\n", [], r"STDOUT_DENY .*key=loss .*D19"),
        ("seed_hex", CLEAN + "zk seed=" + "a1" * 32 + "\n", [], r"STDOUT_DENY .*key=seed"),
        ("response_tokens", CLEAN + "b9 response=[4055]\n", [], r"STDOUT_DENY .*key=response"),
        ("gnorm_secret", CLEAN + "clip " + "grad_" + "norm=0.73\n", [], r"STDOUT_DENY .*key=grad_" + "norm"),
        ("scale_values", CLEAN + "a17 scales=-9,4,7\n", [], r"STDOUT_DENY .*key=scales"),
        ("weight_value", CLEAN + "dbg w=0.0123\n", [], r"STDOUT_DENY .*key=w "),
        ("unknown_key", CLEAN + "dbg w_l0_q0=0.0123\n", [], r"STDOUT_UNKNOWN_KEY .*key=w_l0_q0"),
        ("argmax_text", CLEAN + "argmax token 4055 chosen\n", [], r"STDOUT_DENY .*argmax"),
        ("lr_3e-4", CLEAN.replace("lr6e-4", "lr3e-4"), [], r"key=lr .*status=MISMATCH"),
        ("lr_mixed", CLEAN + "x recipe=lr3e-4,b0.9/0.95,wd0.1,eps1e-8,clip1.0\n", [], r"key=lr .*INCONSISTENT"),
        ("beta2", CLEAN.replace("b0.9/0.95", "b0.9/0.999"), [], r"key=beta2 .*MISMATCH"),
        ("step_t_pinned", CLEAN.replace("STEP_T=1", "STEP_T=2"), [], r"key=step_t .*NOT_ADVANCING"),
        ("step_t_opt19_t2", CLEAN.replace("STEP_T=1", "opt19_hyper=t2").replace("STEP_T=2", "opt19_hyper=t2"),
         [], r"key=step_t .*NOT_ADVANCING"),
        ("old_design", CLEAN.replace("design=0xb9", "design=0xb8"), [], r"key=designs .*MISMATCH"),
        ("missing_gains", CLEAN.replace(" frozen_gains=17", ""), [], r"key=gains .*MISSING"),
        ("missing_step_t", CLEAN.replace(" STEP_T=1", "").replace(" STEP_T=2", ""), [], r"key=step_t .*MISSING"),
        ("record_dev_cut", CLEAN, ["--record"], r"key=tokens_per_step .*DEV_CUT_REFUSED_FOR_RECORD"),
        ("s_wrong", CLEAN.replace("S=256", "S=512"), [], r"key=tokens_per_step .*MISMATCH"),
        ("empty_log", "", [], r"LINT_FAIL no log line"),
        ("debug_on_unflagged", CLEAN + "shape debug_metrics=on\n", [], r"STDOUT_DENY .*key=debug_metrics"),
        ("old_design_in_key", CLEAN + "b8 mr14_0xb8=" + "9c" * 32 + "\n", [], r"key=designs .*old design words 0xb8"),
        ("gains_partly", CLEAN.replace("frozen_gains=17", "gains_frozen=4000/4352"), [], r"key=gains .*MISMATCH"),
        ("scales_s_T", CLEAN + "a17 s_T={10, 13} grad_max_abs=4.163e-1\n", [], r"STDOUT_DENY .*key=s_T"),
        ("pub_st_minus", CLEAN + "a17 pub_st_minus_a17={-10: 24, -9: 32}\n", [], r"STDOUT_DENY .*key=pub_st_minus_a17"),
        ("pub_st_values", CLEAN + "v pub_st=[3,4,10]\n", [], r"STDOUT_DENY .*key=pub_st .*non-count"),
        ("wgrad_claims_non_count", CLEAN + "TV_F8_STEP VERIFIED b3_wgrad_claims=[3,4,10]\n",
         [], r"STDOUT_DENY .*key=b3_wgrad_claims .*non-count"),
        ("update_counts", CLEAN + "chk w_changed=8650752/8655104 e4m3_code_changes=(1->2 2173429/8655104)\n", [],
         r"STDOUT_DENY .*key=w_changed"),
    ]
    neg = [  # each must PASS
        ("clean_dev", CLEAN, [], r"G_RECIPE_DIFF PASS rows=11 dev_cuts=3"),
        ("wgrad_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STP3 b3_wgrad_claims=342/342\n"
         "TV_F8_STEP_WGRAD canonical_rows=57 claims=342/342; producer FLOOR and embedding scatter remain open\n"
         "TV_F8_STEP_PROVE parts(expect 512 main 2048 head 1024 layers 4096 opt19 512 dataset 128 wgrads 256) TVF8_BYTES=8576\n",
         [], r"G_STDOUT_ALLOWLIST PASS"),
        ("gradient_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STP4 b3_wgrad_claims=342/342 "
         "floor_br14_blocks=9/9 optimizer_floor_br14_blocks=9/9 scatter_bridge=1/1 h6_handoff=2/2\n",
         [], r"G_STDOUT_ALLOWLIST PASS"),
        ("head_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STP5 b3_wgrad_claims=342/342 "
         "floor_br14_blocks=9/9 optimizer_floor_br14_blocks=9/9 scatter_bridge=1/1 h6_handoff=2/2 "
         "head_norms=2/2 dlogits_a17_domain=1/1\n", [], r"G_STDOUT_ALLOWLIST PASS"),
        ("joined_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STP6 b3_wgrad_claims=342/342 "
         "floor_br14_blocks=9/9 optimizer_floor_br14_blocks=9/9 scatter_bridge=1/1 h6_handoff=2/2 "
         "head_norms=2/2 dlogits_a17_domain=1/1 head_tail=2/2 interlayer=7/7 ce_denom_rows=255/255 "
         "attention_denom_layers=8/8 vjp_frac_layers=8/8\n", [], r"G_STDOUT_ALLOWLIST PASS"),
        ("extended_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STP7 b3_wgrad_claims=342/342 "
         "floor_br14_blocks=9/9 optimizer_floor_br14_blocks=9/9 scatter_bridge=1/1 h6_handoff=2/2 "
         "head_norms=2/2 dlogits_a17_domain=1/1 head_tail=2/2 interlayer=7/7 ce_denom_rows=255/255 "
         "attention_denom_layers=8/8 vjp_frac_layers=8/8 attention_numerator_heads=32/32 "
         "dlogits_a17_scale_slices=4/4 layer_row_scales=16/16 mlp_up_layers=8/8 "
         "attention_prob_transposes=8/8 loss_numerator_rows=255/255\n", [], r"G_STDOUT_ALLOWLIST PASS"),
        ("operand_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STP8 b3_wgrad_claims=342/342 "
         "floor_br14_blocks=9/9 optimizer_floor_br14_blocks=9/9 scatter_bridge=1/1 h6_handoff=2/2 "
         "head_norms=2/2 dlogits_a17_domain=1/1 head_tail=2/2 interlayer=7/7 ce_denom_rows=255/255 "
         "attention_denom_layers=8/8 vjp_frac_layers=8/8 attention_numerator_heads=32/32 "
         "dlogits_a17_scale_slices=4/4 layer_row_scales=16/16 mlp_up_layers=8/8 "
         "attention_prob_transposes=8/8 loss_numerator_rows=255/255 b3_forward_operands=112/112 "
         "b3_dgrad_gemms=88/88 b3_dgrad_model_claims=56/56\n", [], r"G_STDOUT_ALLOWLIST PASS"),
        ("b2_silu_prime_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STP9 b2_silu_prime_layers=8/8\n",
         [], r"G_STDOUT_ALLOWLIST PASS"),
        ("gnf_a17_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STPA gnf_a17_openings=2/2\n",
         [], r"G_STDOUT_ALLOWLIST PASS"),
        ("masked_row_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STPC masked_loss_row=1/1 operand_grids=5/5\n",
         [], r"G_STDOUT_ALLOWLIST PASS"),
        ("x0_frac_receipt", CLEAN + "TV_F8_STEP VERIFIED archive=TVF8STPB x0_frac_openings=1/1\n",
         [], r"G_STDOUT_ALLOWLIST PASS"),
        ("debug_loss", CLEAN + "[DEBUG] loss=6.817 " + "grad_" + "norm=0.73\n", ["--debug-metrics"], r"G_STDOUT_ALLOWLIST PASS"),
        ("debug_kv_loss", CLEAN + "metrics loss=6.817\n", ["--debug-metrics"], r"G_STDOUT_ALLOWLIST PASS"),
        ("debug_scales", CLEAN + "a17 s_T={10, 13} grad_max_abs=4.163e-1 pub_st_eq_a17=1/57 debug_metrics=on\n",
         ["--debug-metrics"], r"G_STDOUT_ALLOWLIST PASS"),
        ("loss_mask_public", CLEAN + "bwd loss_mask=Full(255/256) ce_n=255\n", [], r"G_STDOUT_ALLOWLIST PASS"),
        ("redacted_seed", CLEAN + "zk seed=<redacted> salt=REDACTED\n", [], r"G_STDOUT_ALLOWLIST PASS"),
        ("count_only", CLEAN + "v pub_st=57 o_end=[5,6,8] ZKML_LR=<unset>\nTV_F8_M2_SCRUB total=0 rg=0 a17=0\n", [],
         r"G_STDOUT_ALLOWLIST PASS"),
        ("commit_hex", CLEAN + "chain or14_link=" + "0f" * 32 + " mr14_root=" + "1e" * 32 + "\n", [],
         r"G_STDOUT_ALLOWLIST PASS"),
        ("allow_key_flag", CLEAN + "x new_public_counter=3\n", ["--allow-key", "^new_public_counter$"],
         r"G_STDOUT_ALLOWLIST PASS"),
        ("tile_record", CLEAN.replace("S=256", "S=8192").replace("frozen_gains=17", "frozen_gains=0")
         .replace("tensor_wide_scales=true", "tensor_wide_scales=false"), ["--record"],
         r"G_RECIPE_DIFF PASS rows=11 dev_cuts=0 record=1"),
        ("log_forms", CLEAN.replace("S=256 frozen_gains=17", "batch=train[0:256] gains=17 frozen 1.0")
         .replace("STEP_T=1", "opt19_hyper=t1").replace("STEP_T=2", "opt19_hyper=t2")
         + "x mr14_0xf9=" + "3b" * 32 + " gains_frozen=4352/4352 debug_metrics=off\n", [],
         r"G_RECIPE_DIFF PASS rows=11 dev_cuts=3"),
    ]
    npos = nneg = 0
    good = True
    for name, text, argv, want in pos:
        ok, out = case(text, argv)
        hit = re.search(want, out) is not None
        fine = (not ok) and hit
        npos += fine
        good &= fine
        print(f"SELFTEST positive {name}: {'ok' if fine else 'WRONG'} (lint_ok={ok} rule_hit={hit})")
    for name, text, argv, want in neg:
        ok, out = case(text, argv)
        hit = re.search(want, out) is not None
        fine = ok and hit
        nneg += fine
        good &= fine
        print(f"SELFTEST negative {name}: {'ok' if fine else 'WRONG'} (lint_ok={ok} want_hit={hit})")
        if not fine:
            print(out)
    good &= npos == len(pos) and nneg == len(neg) and npos > 0 and nneg > 0
    print(f"TV_STDOUT_RECIPE_LINT_SELFTEST {'PASS' if good else 'FAIL'} positive={npos}/{len(pos)} "
          f"negative={nneg}/{len(neg)}")
    return 0 if good else 1


def main():
    a = parser().parse_args()
    if a.self_test:
        return selftest()
    if not a.logs:
        print("TV_STDOUT_RECIPE_LINT FAIL no log given")
        return 2
    plan, src = load_plan(a.plan)
    texts = []
    for p in a.logs:
        if not os.path.exists(p):
            print(f"TV_STDOUT_RECIPE_LINT FAIL missing log {p}")
            return 2
        texts.append((os.path.basename(p), open(p, errors="replace").read()))
    ok, res = run(texts, a, plan, src)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    print(f"TV_STDOUT_RECIPE_LINT {'PASS' if ok else 'FAIL'} logs={len(texts)} lines={res['lines']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
