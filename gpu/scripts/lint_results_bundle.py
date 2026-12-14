#!/usr/bin/env python3
"""Consistency checks for recorded GPU training logs.

Author: Deepak Buddha.

Checks agreement within a measurement log bundle. This command reads logs
and their recorded digests. Use the standalone verifier and proof archives
to verify the cryptographic claims.

Checks:
  F1. G-BINARY-PIN across SHA256SUMS.txt, prove.out, controls.log, epoch_stab,
      taint/PINS.sha256, sanitizer/PINS.sha256, and sanitizer/COMPOSED_SAN.txt.
  F2. Recorded chain status (v_chain.out, obligations=6/6, pinned H_D slots) and
      the recorded outcomes of the named controls.
  F3. D38 prod SASS taint: >= 16 cuda/tv/*.cu files, 0 spills/branches/guards
      (only documented OC6 rg_table.cu index=2 allowed).
  F4. 4/4 compute-sanitizer: TV_SAN_SWEEP PASS across all 4 tools + composed
      memcheck, synccheck, and initcheck or Arm P poison pair (a5+3c).
  F5. Stability and VRAM creep across >= min_steps steps (<= 2 MiB creep).
  F6. Verbatim cross-model audit report present with APPROVE_FREEZE* verdict.

Usage:
  python3 scripts/lint_results_bundle.py --self-test
  python3 scripts/lint_results_bundle.py --bundle-dir experimental_results/02_proved_training_h100_sxm
"""
import argparse
import os
import re
import sys
import tempfile
import time

REQUIRED_FORGERY_CLASSES = (
    "F-grad-swap",
    "F-model-swap",
    "F-scale",
    "F-hyper",
    "F-clip",
    "F-recast",
    "F-mask",
    "F-dataset",
    "F-handoff",
)
REQUIRED_SAN_TOOLS = ("memcheck", "synccheck", "racecheck", "initcheck")
REQUIRED_COMPOSED_SAN = ("memcheck", "synccheck")
APPROVE_VERDICTS = ("APPROVE_FREEZE", "APPROVE_FREEZE_WITH_P1_FIXES")


def read_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def parse_pins(path):
    pins = {}
    for ln in read_text(path).splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            pins[os.path.basename(parts[1])] = parts[0]
    return pins


def check_bundle(bundle_dir, min_steps=25):
    errs = []
    checks = 0

    # F1. G-BINARY-PIN across prove, controls, epoch, taint, san.
    pins_path = os.path.join(bundle_dir, "SHA256SUMS.txt")
    prove_path = os.path.join(bundle_dir, "prove.out")
    checks += 1
    pins = {}
    if not os.path.exists(pins_path):
        errs.append("F1_BINARY_PIN: missing SHA256SUMS.txt")
    else:
        pins = parse_pins(pins_path)
        for req_bin in ("tv_f8_m2_prove", "tv_m2_verify"):
            if req_bin not in pins:
                errs.append(f"F1_BINARY_PIN: {req_bin} missing from SHA256SUMS.txt")
        if not os.path.exists(prove_path):
            errs.append("F1_BINARY_PIN: missing prove.out")
        else:
            ptxt = read_text(prove_path)
            for key, bname in (
                ("self_exe_sha256", "tv_f8_m2_prove"),
                ("verify_bin_sha256", "tv_m2_verify"),
            ):
                m = re.search(rf"\b{key}=([0-9a-f]{{64}})\b", ptxt)
                if not m:
                    errs.append(f"F1_BINARY_PIN: {key} missing from prove.out")
                elif bname in pins and pins[bname] != m.group(1):
                    errs.append(f"F1_BINARY_PIN: prove.out {bname} mismatch")
        for fn in ("controls.log", "epoch_stab.out", os.path.join("sanitizer", "COMPOSED_SAN.txt")):
            fp = os.path.join(bundle_dir, fn)
            if os.path.exists(fp):
                ftxt = read_text(fp)
                for key, bname in (
                    ("self_exe_sha256", "tv_f8_m2_prove"),
                    ("verify_bin_sha256", "tv_m2_verify"),
                    ("prove_bin_sha256", "tv_f8_m2_prove"),
                ):
                    for m in re.finditer(rf"\b{key}=([0-9a-f]{{64}})\b", ftxt):
                        if bname in pins and pins[bname] != m.group(1):
                            errs.append(f"F1_BINARY_PIN: {fn} {bname} mismatch")
        for sub in ("taint", "sanitizer"):
            sp_pin = os.path.join(bundle_dir, sub, "PINS.sha256")
            if not os.path.exists(sp_pin) or not parse_pins(sp_pin):
                errs.append(f"F1_BINARY_PIN: missing or empty {sub}/PINS.sha256")

    # F2. Recorded chain status + 9/9 semantic forgeries.
    vchain_path = os.path.join(bundle_dir, "v_chain.out")
    checks += 1
    if not os.path.exists(vchain_path):
        errs.append("F2_CHAIN: missing v_chain.out")
    else:
        vtxt = read_text(vchain_path)
        if "TV_M2_F8_CHAIN VERIFIED" not in vtxt or "obligations=6/6" not in vtxt:
            errs.append("F2_CHAIN: missing VERIFIED or obligations=6/6")
        if "dataset_slot_idx=unpinned" in vtxt:
            errs.append("F2_CHAIN: dataset_slot_idx=unpinned in v_chain.out")
        if "grads=b3_br14_tied:MATCH" in vtxt:
            errs.append("F2_CHAIN: overstated grads=b3_br14_tied:MATCH")

    ctrl_path = os.path.join(bundle_dir, "controls.log")
    checks += 1
    if not os.path.exists(ctrl_path):
        errs.append("F2_FORGERY: missing controls.log")
    else:
        ctxt = read_text(ctrl_path)
        if not re.search(r"CTRL\s+honest\S*\s+rc=0", ctxt):
            errs.append("F2_FORGERY: missing honest control rc=0")
        for cls in REQUIRED_FORGERY_CLASSES:
            p_c = rf"CTRL\s+{re.escape(cls)}\S*\s+rc=1\s+first_refusal=REFUSED"
            p_f = rf"TV_F8_FORGE_CTRL[^\n]*class={re.escape(cls)}\b[^\n]*refused=true"
            if not (re.search(p_c, ctxt) or re.search(p_f, ctxt)):
                errs.append(f"F2_FORGERY: {cls} not refused in controls.log")

    # F3. D38 prod SASS taint: >= 16 files, 0 spills (OC6 index=2 only).
    taint_path = os.path.join(bundle_dir, "taint", "SUMMARY_TAINT.txt")
    checks += 1
    if not os.path.exists(taint_path):
        errs.append("F3_PROD_TAINT: missing taint/SUMMARY_TAINT.txt")
    else:
        prod_files = set()
        for ln in read_text(taint_path).splitlines():
            parts = [x.strip() for x in ln.split("|")]
            if len(parts) < 10 or parts[1] != "prod":
                continue
            fn = parts[0]
            cm = re.fullmatch(r"(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)", parts[6])
            if not cm:
                errs.append(f"F3_PROD_TAINT: {fn} bad counts {parts[6]!r}")
                continue
            br, sp, ix, gd, vl, ur, ud = [int(cm.group(i)) for i in range(1, 8)]
            taint_col, verd_col = parts[7], parts[9]
            rm = parts[8].split()
            stack_bad = (len(rm) >= 4 and (rm[1] != "0" or rm[2] != "0" or rm[3] != "0"))
            prod_files.add(fn)
            if br or sp or gd or vl or ur or ud:
                errs.append(f"F3_PROD_TAINT: {fn} nonzero ({br}/{sp}/{ix}/{gd}/{vl}/{ur}/{ud})")
            elif ix and not (fn == "rg_table.cu" and ix == 2):
                errs.append(f"F3_PROD_TAINT: {fn} unexpected index={ix}")
            elif fn != "rg_table.cu" and (taint_col != "TAINT_PASS" or not verd_col.startswith("PASS")):
                errs.append(f"F3_PROD_TAINT: {fn} bad status ({taint_col} / {verd_col})")
            if stack_bad:
                errs.append(f"F3_PROD_TAINT: {fn} stack/local/LDL-STL nonzero")
        if len(prod_files) < 16:
            errs.append(f"F3_PROD_TAINT: expected >= 16 prod files, got {len(prod_files)}")

    # F4. 4/4 compute-sanitizer (KAT sweep + composed binary).
    san_path = os.path.join(bundle_dir, "sanitizer", "SUMMARY_SAN.txt")
    checks += 1
    if not os.path.exists(san_path):
        errs.append("F4_SANITIZER: missing sanitizer/SUMMARY_SAN.txt")
    else:
        stxt = read_text(san_path)
        if "TV_SAN_SWEEP PASS" not in stxt:
            errs.append("F4_SANITIZER: missing TV_SAN_SWEEP PASS")
        hdr_tools = []
        run_h = 0
        for ln in stxt.splitlines():
            parts = [x.strip() for x in ln.split("|")]
            if len(parts) >= 9 and parts[0] == "key":
                hdr_tools = parts[5:-1]
                for rt in REQUIRED_SAN_TOOLS:
                    if rt not in hdr_tools:
                        errs.append(f"F4_SANITIZER: tool {rt} missing")
                continue
            if hdr_tools and len(parts) == len(hdr_tools) + 6:
                if parts[-1] == "NOT_RUN":
                    continue
                run_h += 1
                if parts[-1] != "PASS":
                    errs.append(f"F4_SANITIZER: {parts[0]} verdict={parts[-1]}")
                for tn, cell in zip(hdr_tools, parts[5:-1]):
                    if cell != "0":
                        errs.append(f"F4_SANITIZER: {parts[0]} {tn}={cell}")
        if run_h < 15:
            errs.append(f"F4_SANITIZER: expected >= 15 harnesses, got {run_h}")

    comp_san = os.path.join(bundle_dir, "sanitizer", "COMPOSED_SAN.txt")
    checks += 1
    if not os.path.exists(comp_san):
        errs.append("F4_SANITIZER: missing sanitizer/COMPOSED_SAN.txt")
    else:
        seen_comp = set()
        arm_p = set()
        for ln in read_text(comp_san).splitlines():
            if ln.startswith("ARM_P "):
                mp = re.search(r"\bpoison=(a5|3c)\b", ln)
                if mp and "exit=0" in ln and "verified_oop=1" in ln:
                    arm_p.add(mp.group(1))
                continue
            if ln.startswith("SAN_DONE "):
                parts = ln.split()
                if len(parts) >= 4:
                    tool = parts[2]
                    seen_comp.add(tool)
                    if "exit=0" not in ln or "ERROR SUMMARY: 0 errors" not in ln:
                        errs.append(f"F4_SANITIZER: composed {tool} failed")
        for rt in REQUIRED_COMPOSED_SAN:
            if rt not in seen_comp:
                errs.append(f"F4_SANITIZER: composed {rt} missing")
        if "initcheck" not in seen_comp and arm_p != {"a5", "3c"}:
            errs.append("F4_SANITIZER: composed initcheck or Arm P (a5+3c) missing")

    # F5. Stability and VRAM creep across >= min_steps steps.
    ep_path = os.path.join(bundle_dir, "epoch_stab.out")
    checks += 1
    if not os.path.exists(ep_path):
        errs.append("F5_STABILITY: missing epoch_stab.out")
    else:
        ep_pat = (
            r"TV_F8_EPOCH_STEP\s+t=(\d+)/\d+[^\n]*verified_out_of_process=(true|false)"
            r"[^\n]*dev_used_mib=(\d+)[^\n]*live_commitments=(\d+)"
        )
        steps = re.findall(ep_pat, read_text(ep_path))
        if len(steps) < min_steps:
            errs.append(f"F5_STABILITY: expected >= {min_steps} steps, got {len(steps)}")
        else:
            for t, vrf, _, lc in steps:
                if vrf != "true":
                    errs.append(f"F5_STABILITY: step {t} verify={vrf}")
                if int(lc) > 1:
                    errs.append(f"F5_STABILITY: step {t} live_commitments={lc}")
            v_ss0, vlast = int(steps[1][2]), int(steps[-1][2])
            if vlast - v_ss0 > 2:
                errs.append(f"F5_VRAM_CREEP: +{vlast - v_ss0} MiB > 2")

    # F6. Verbatim cross-model audit report with APPROVE_* verdict.
    aud_dir = os.path.join(bundle_dir, "audits")
    checks += 1
    if not os.path.isdir(aud_dir):
        errs.append("F6_AUDIT_TRAIL: missing audits/")
    else:
        mds = sorted(f for f in os.listdir(aud_dir) if f.endswith(".md"))
        approved = False
        for fn in mds:
            lines = [ln.strip() for ln in read_text(os.path.join(aud_dir, fn)).splitlines() if ln.strip()]
            v = lines[0] if lines else ""
            if v.startswith(("HOLD_FREEZE", "REJECT")):
                errs.append(f"F6_AUDIT_TRAIL: {fn} verdict={v}")
            if v in APPROVE_VERDICTS:
                approved = True
        if not approved:
            errs.append("F6_AUDIT_TRAIL: no APPROVE_FREEZE* verdict found")

    return checks, errs


def self_test():
    with tempfile.TemporaryDirectory() as td:
        for sub in ("taint", "sanitizer", "audits"):
            os.makedirs(os.path.join(td, sub))
        sp, sv = "a" * 64, "b" * 64
        open(os.path.join(td, "SHA256SUMS.txt"), "w").write(f"{sp} tv_f8_m2_prove\n{sv} tv_m2_verify\n")
        open(os.path.join(td, "prove.out"), "w").write(f"self_exe_sha256={sp} verify_bin_sha256={sv}\n")
        open(os.path.join(td, "v_chain.out"), "w").write("TV_M2_F8_CHAIN VERIFIED obligations=6/6 dataset_slot_idx=0,32\n")
        open(os.path.join(td, "controls.log"), "w").write(
            "\n".join(
                [f"prove_bin_sha256={sp} verify_bin_sha256={sv}", "CTRL honest-1 rc=0 first_refusal=NONE"]
                + [f"CTRL {c} rc=1 first_refusal=REFUSED" for c in REQUIRED_FORGERY_CLASSES]
            ) + "\n"
        )
        for sub in ("taint", "sanitizer"):
            open(os.path.join(td, sub, "PINS.sha256"), "w").write(f"{'d'*64} cuda/tv/b3_bwd_wit.cu\n")
        open(os.path.join(td, "taint", "SUMMARY_TAINT.txt"), "w").write(
            "\n".join(
                [f"k{i}.cu | prod | 11 | 22 | 1/1 | 10 | 0/0/0/0/0/0/0 | TAINT_PASS | 30 0 0 0 | PASS" for i in range(15)]
                + ["rg_table.cu | prod | 11 | 22 | 79/79 | 100 | 0/0/2/0/0/0/0 | TAINT_FAIL | 108 0 0 0 | FAIL"]
            ) + "\n"
        )
        open(os.path.join(td, "sanitizer", "SUMMARY_SAN.txt"), "w").write(
            "\n".join(
                ["key | file | cu_sha256 | bin_sha256 | kat (count) | memcheck | synccheck | racecheck | initcheck | verdict"]
                + [f"h{i} | h{i}.cu | 11 | 22 | PASS (10) | 0 | 0 | 0 | 0 | PASS" for i in range(16)]
                + ["TV_SAN_SWEEP PASS harnesses=16 not_run=1 tool_runs=64"]
            ) + "\n"
        )
        open(os.path.join(td, "sanitizer", "COMPOSED_SAN.txt"), "w").write(
            f"SAN_DONE composed memcheck exit=0 ========= ERROR SUMMARY: 0 errors\n"
            f"SAN_DONE composed synccheck exit=0 ========= ERROR SUMMARY: 0 errors\n"
            f"ARM_P poison=a5 exit=0 verified_oop=1 prove_bin_sha256={sp} verify_bin_sha256={sv}\n"
            f"ARM_P poison=3c exit=0 verified_oop=1 prove_bin_sha256={sp} verify_bin_sha256={sv}\n"
        )
        open(os.path.join(td, "epoch_stab.out"), "w").write(
            "\n".join(
                f"TV_F8_EPOCH_STEP t={i}/25 verified_out_of_process=true dev_used_mib=38199 live_commitments=1"
                for i in range(1, 26)
            ) + "\n"
        )
        open(os.path.join(td, "audits", "audit.md"), "w").write("APPROVE_FREEZE\n")
        c, e = check_bundle(td)
        assert c == 8 and not e, f"clean bundle failed: {e}"
        # Negative control: HOLD_FREEZE audit must fail.
        open(os.path.join(td, "audits", "audit.md"), "w").write("HOLD_FREEZE\n")
        _, e = check_bundle(td)
        assert any("F6_AUDIT_TRAIL" in x for x in e)
        # Negative control: digest mismatch must fail.
        open(os.path.join(td, "audits", "audit.md"), "w").write("APPROVE_FREEZE\n")
        open(os.path.join(td, "prove.out"), "w").write(f"self_exe_sha256={'c'*64} verify_bin_sha256={sv}\n")
        _, e = check_bundle(td)
        assert any("F1_BINARY_PIN" in x for x in e)
        # Negative control: non-rg_table TAINT_FAIL row must fail even with 0/0/... counts.
        open(os.path.join(td, "taint", "SUMMARY_TAINT.txt"), "w").write(
            "\n".join(
                ["k0.cu | prod | 11 | 22 | 1/1 | 10 | 0/0/0/0/0/0/0 | TAINT_FAIL | 30 0 0 0 | FAIL"]
                + [f"k{i}.cu | prod | 11 | 22 | 1/1 | 10 | 0/0/0/0/0/0/0 | TAINT_PASS | 30 0 0 0 | PASS" for i in range(1, 15)]
                + ["rg_table.cu | prod | 11 | 22 | 79/79 | 100 | 0/0/2/0/0/0/0 | TAINT_FAIL | 108 0 0 0 | FAIL"]
            ) + "\n"
        )
        _, e = check_bundle(td)
        assert any("F3_PROD_TAINT" in x and "k0.cu" in x for x in e)
    print("LINT_RESULTS_BUNDLE_SELFTEST PASS controls=4/4")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bundle-dir", help="Measurement log directory to lint")
    ap.add_argument("--min-steps", type=int, default=25)
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.bundle_dir:
        ap.error("pass --bundle-dir or --self-test")
    t0 = time.monotonic()
    checks, errs = check_bundle(args.bundle_dir, min_steps=args.min_steps)
    ms = (time.monotonic() - t0) * 1000.0
    if errs:
        print(f"LINT_RESULTS_BUNDLE FAIL checks={checks} errs={len(errs)} ms={ms:.1f}")
        for e in errs:
            print("  FAIL:", e)
        return 1
    print(f"LINT_RESULTS_BUNDLE PASS checks={checks} ms={ms:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
