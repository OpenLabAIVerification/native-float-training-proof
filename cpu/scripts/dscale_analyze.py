#!/usr/bin/env python3
"""M0-B analysis: log-log slopes of each cost bucket vs d_model.

Reads the per-run logs written by `scripts/dscale_sweep.sh` (their `DSCALE_CSV`
summary line plus the FULL prove-stage table) and reports, per bucket, the
absolute time, the per-element time under two normalisations, and the fitted
log-log slope.

For the historical sweep at `full_zkp_training@8ce4b36f:cpu/bench_logs/dscale2`,
pass the directory containing the archived logs as the first argument.

The 1/d law in §1 of
`full_zkp_training@8ce4b36f:cpu/docs/archive/CODESIGN_ARCHITECTURE.md`
says prover cost is linear in tensor elements while native compute grows
with d. Its testable form at fixed
seq/batch/L: time-per-activation-element must be FLAT in d, i.e. log-log slope 0
against d. A slope near +1 means the bucket is paying per WEIGHT element (weights
grow as d^2, activations as d^1); a strongly negative slope means a d-independent
fixed cost is amortising away.

Estimator: the MINIMUM over reps. This is a shared desktop; contention only ever
makes a run slower, so min is the least-contaminated estimate of the machine's
cost. The full spread is printed so the reader can judge.
"""
import sys
import os
import re
import math
import glob
from collections import defaultdict

FIELDS = ["d_model", "d_ff", "vocab", "seq", "layers", "nq", "nkv", "d_head",
          "witness_ms", "primes_ms", "prove_ms", "verify_ms", "commit_ms", "open_ms",
          "n_act", "n_w", "rss_mb", "stages"]

# Stages that NEST others (shares of wall time, not a partition). Excluded from
# the leaf-level offender ranking.
COMPOSITE = {"train.attn", "train.mlp", "train.head", "train.embed"}

# Empirical classification of the leaf prove stages, MEASURED by the seq sweep at
# fixed d (scripts/dscale_seq_sweep.sh): a stage whose cost is ~invariant when the
# token count quadruples is doing per-WEIGHT-element work; one that scales ~seq^1
# is doing per-TOKEN (activation) work. Numbers in the comments are the measured
# seq exponents at d=1024, seq 32->128.
WEIGHT_SIDE = {
    "mlp.master_cast",           # 0.05
    "mlp.fwd_mm",                # -0.01
    "mlp.diamond_mm",            # 0.06
    "cast.reveal_build",         # 0.13
    "cast.absorb",               # 0.16
    "mlp.proj_mm",               # 0.19
    "cast.evals",                # 0.21
    "mm_virtual.sumcheck",       # 0.24
    "mm_virtual.operand_build",  # 0.34
    "mm_batch.sumcheck",         # 0.37
}
TOKEN_SIDE = {
    "mm_batch.operand_build",       # 0.53
    "batch_two_multi.operand_build",  # 0.60
    "batch_two_multi.sumcheck",     # 0.81
    "batch_two.operand_build",      # 0.83
    "batch_two.sumcheck",           # 1.02
    "mlp.dmul",                     # 1.07
    "ext.hadamard",                 # 1.07
    "mlp.dsilu",                    # 1.16
}

STAGE_RE = re.compile(r"^\s+([0-9.]+) ms\s+(\d+) calls\s+(\S+)\s*$")
RUSAGE_RE = re.compile(r"^RUSAGE user=([0-9.]+) sys=([0-9.]+) elapsed=([0-9.]+) maxrssKB=(\d+)")


def parse_log(path):
    rec, stages, in_prove = None, {}, False
    cpu_s = wall_s = 0.0
    for line in open(path):
        m = RUSAGE_RE.match(line)
        if m:
            cpu_s = float(m.group(1)) + float(m.group(2))
            wall_s = float(m.group(3))
        if line.startswith("DSCALE_CSV,"):
            parts = line.strip()[len("DSCALE_CSV,"):].split(",")
            rec = dict(zip(FIELDS, parts))
            for k in FIELDS[:-1]:
                rec[k] = float(rec[k])
        if line.strip().startswith("PROVE"):
            in_prove = True
            continue
        if in_prove:
            m = STAGE_RE.match(line.rstrip("\n"))
            if m:
                stages[m.group(3)] = (float(m.group(1)), int(m.group(2)))
            elif line.strip():
                in_prove = False
    if rec is None:
        return None
    rec["stage_ms"] = stages
    rec["log"] = os.path.basename(path)
    rec["cpu_ms"] = cpu_s * 1e3
    rec["wall_ms"] = wall_s * 1e3
    return rec


def slope(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    n = len(lx)
    mx, my = sum(lx) / n, sum(ly) / n
    den = sum((a - mx) ** 2 for a in lx)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / den


def verdict(sp):
    if abs(sp) < 0.15:
        return "FLAT           -> 1/d law HOLDS"
    if sp <= -0.15:
        return "FALLS          -> d-independent fixed cost amortising away"
    if sp >= 0.85:
        return "GROWS ~linearly-> pays per WEIGHT element (d^2), law BROKEN"
    return "GROWS          -> per-element cost rises with d, law BROKEN"


def main(logdir):
    rows = [r for r in (parse_log(p) for p in sorted(glob.glob(os.path.join(logdir, "d*_rep*.log")))) if r]
    if not rows:
        sys.exit(f"no parsable runs in {logdir}")
    byd = defaultdict(list)
    for r in rows:
        byd[r["d_model"]].append(r)
    ds = sorted(byd)

    def mn(d, key):
        return min(r[key] for r in byd[d])

    def spread(d, key):
        v = [r[key] for r in byd[d]]
        return max(v) / max(1e-9, min(v))

    def stage(d, name):
        return min(r["stage_ms"].get(name, (0.0, 0))[0] for r in byd[d])

    def calls(d, name):
        return max(r["stage_ms"].get(name, (0.0, 0))[1] for r in byd[d])

    print("=== ABSOLUTE (ms, min over reps) ===")
    print(f"{'d':>6} {'reps':>4} {'wit':>9} {'primes':>8} {'prove':>9} {'verify':>9} {'commit':>9} "
          f"{'open':>8} {'lay.prv':>9} {'head.prv':>9} {'N_res':>9} {'N_w':>11} {'RSS(MB)':>8}")
    for d in ds:
        lay = stage(d, "train.attn") + stage(d, "train.mlp")
        head = stage(d, "train.head") + stage(d, "train.embed")
        n_res = mn(d, "layers") * mn(d, "seq") * d
        print(f"{int(d):>6} {len(byd[d]):>4} {mn(d,'witness_ms'):>9.1f} {mn(d,'primes_ms'):>8.1f} "
              f"{mn(d,'prove_ms'):>9.1f} {mn(d,'verify_ms'):>9.1f} {mn(d,'commit_ms'):>9.1f} "
              f"{mn(d,'open_ms'):>8.1f} {lay:>9.1f} {head:>9.1f} {int(n_res):>9} {int(mn(d,'n_w')):>11} "
              f"{int(mn(d,'rss_mb')):>8}")

    print("\n=== SPREAD (max/min over reps) ===")
    for d in ds:
        print(f"  d={int(d):>5} n={len(byd[d])}  wit {spread(d,'witness_ms'):.2f}x  prove {spread(d,'prove_ms'):.2f}x "
              f" verify {spread(d,'verify_ms'):.2f}x  commit {spread(d,'commit_ms'):.2f}x  open {spread(d,'open_ms'):.2f}x")

    # Contention cross-check: whole-process CPU time (user+sys) is much less
    # sensitive to a co-running sibling job than wall time. If the CPU-time slope
    # tracks the wall-time slope, the wall numbers are not a contention artefact.
    if any(r["cpu_ms"] > 0 for r in rows):
        print("\n=== CONTENTION CROSS-CHECK: whole-process CPU time (user+sys), min over reps ===")
        print(f"{'d':>6} {'cpu(s)':>9} {'wall(s)':>9} {'cores':>6} {'cpu/N_res(us)':>14}")
        cpts = []
        for d in ds:
            c, w = mn(d, "cpu_ms") / 1e3, mn(d, "wall_ms") / 1e3
            if c <= 0:
                continue
            n_res = mn(d, "layers") * mn(d, "seq") * d
            cpts.append((d, c))
            print(f"{int(d):>6} {c:>9.1f} {w:>9.1f} {c/max(w,1e-9):>6.1f} {c*1e6/n_res:>14.1f}")
        if len(cpts) >= 2:
            print(f"  log-log slope of CPU time vs d: {slope([p[0] for p in cpts],[p[1] for p in cpts]):.2f} "
                  f"(per activation element: {slope([p[0] for p in cpts],[p[1]/(2*32*p[0]) for p in cpts]):.2f})")

    hdr = ["witness", "prove", "layer_prove", "head_prove", "verify", "commit", "open"]

    def bucket_vals(d):
        return [mn(d, "witness_ms"), mn(d, "prove_ms"),
                stage(d, "train.attn") + stage(d, "train.mlp"),
                stage(d, "train.head") + stage(d, "train.embed"),
                mn(d, "verify_ms"), mn(d, "commit_ms"), mn(d, "open_ms")]

    print("\n=== PER-ELEMENT (ns/elem), N_res = L*seq*d  (layer activation elements) ===")
    print(f"{'d':>6} " + " ".join(f"{h:>12}" for h in hdr))
    series = defaultdict(list)
    for d in ds:
        n_res = mn(d, "layers") * mn(d, "seq") * d
        vals = bucket_vals(d)
        for h, v in zip(hdr, vals):
            series[h].append((d, v, v * 1e6 / n_res))
        print(f"{int(d):>6} " + " ".join(f"{v*1e6/n_res:>12.1f}" for v in vals))

    print("\n=== PER-ELEMENT (ns/elem), N_tot = N_res + weight elements ===")
    print(f"{'d':>6} " + " ".join(f"{h:>12}" for h in hdr))
    for d in ds:
        n_tot = mn(d, "layers") * mn(d, "seq") * d + mn(d, "n_w")
        print(f"{int(d):>6} " + " ".join(f"{v*1e6/n_tot:>12.3f}" for v in bucket_vals(d)))

    print("\n=== LOG-LOG SLOPES vs d ===")
    print(f"{'bucket':>14} {'d^a (abs)':>11} {'per-N_res':>11}  verdict")
    for h in hdr:
        pts = [p for p in series[h] if p[1] > 0]
        if len(pts) < 2:
            continue
        sa = slope([p[0] for p in pts], [p[1] for p in pts])
        sp = slope([p[0] for p in pts], [p[2] for p in pts])
        print(f"{h:>14} {sa:>11.2f} {sp:>11.2f}  {verdict(sp)}")

    dmin, dmax = ds[0], ds[-1]
    ratio = dmax / dmin
    print(f"\n=== LEAF PROVE STAGES: growth {int(dmin)} -> {int(dmax)} (composites excluded) ===")
    names = set()
    for d in ds:
        for r in byd[d]:
            names |= set(r["stage_ms"])
    out = []
    for n in sorted(names - COMPOSITE):
        big, small = stage(dmax, n), stage(dmin, n)
        if big <= 0:
            continue
        exp = math.log(big / small) / math.log(ratio) if small > 0 else float("nan")
        out.append((big, n, small, exp, calls(dmin, n), calls(dmax, n)))
    out.sort(reverse=True)
    tot = sum(o[0] for o in out)
    print(f"{'stage':>26} {'ms@dmax':>9} {'%prove':>7} {'ms@dmin':>9} {'d^a':>6} {'calls dmin->dmax':>18}")
    pv = mn(dmax, "prove_ms")
    for big, n, small, exp, c0, c1 in out[:20]:
        print(f"{n:>26} {big:>9.1f} {100*big/pv:>6.1f}% {small:>9.1f} {exp:>6.2f} {c0:>8} -> {c1:<8}")
    print(f"{'(leaf sum)':>26} {tot:>9.1f} {100*tot/pv:>6.1f}%")

    print("\n=== PROVE SPLIT by the seq-measured stage class (weight-side vs token-side) ===")
    print(f"{'d':>6} {'weight-side':>12} {'token-side':>11} {'unattributed':>13} {'weight %':>9} {'token %':>8} "
          f"{'tok ns/act-el':>14} {'wgt ns/wgt-el':>14}")
    wpts, tpts = [], []
    for d in ds:
        w = sum(stage(d, n) for n in WEIGHT_SIDE)
        t = sum(stage(d, n) for n in TOKEN_SIDE)
        pv = mn(d, "prove_ms")
        n_res = mn(d, "layers") * mn(d, "seq") * d
        wpts.append((d, w * 1e6 / mn(d, "n_w")))
        tpts.append((d, t * 1e6 / n_res))
        print(f"{int(d):>6} {w:>12.1f} {t:>11.1f} {pv-w-t:>13.1f} {100*w/pv:>8.1f}% {100*t/pv:>7.1f}% "
              f"{t*1e6/n_res:>14.0f} {w*1e6/mn(d,'n_w'):>14.1f}")
    print(f"  slope of token-side ns per ACTIVATION element vs d: {slope([p[0] for p in tpts],[p[1] for p in tpts]):+.2f}"
          f"   (0 => linear in activation elements)")
    print(f"  slope of weight-side ns per WEIGHT     element vs d: {slope([p[0] for p in wpts],[p[1] for p in wpts]):+.2f}"
          f"   (0 => linear in weight elements)")

    # Two-term element model: t = a*N_res + b*N_w. This is the §1 claim made
    # explicit — "linear in tensor elements" with a separate per-element constant
    # for activation elements (which grow as d) and weight elements (which grow
    # as d^2). If it fits, the buckets are linear in elements and the only
    # question is which element class dominates at a given (d, tokens).
    print("\n=== TWO-TERM ELEMENT MODEL   t = a*N_res + b*N_w   (relative-error LSQ) ===")
    print(f"{'bucket':>14} {'a ns/act-elem':>14} {'b ns/wgt-elem':>14} {'max |rel err|':>14} "
          f"{'weight share @dmax':>19}")
    for i, h in enumerate(hdr):
        xs = [(mn(d, "layers") * mn(d, "seq") * d, mn(d, "n_w"), bucket_vals(d)[i]) for d in ds]
        xs = [x for x in xs if x[2] > 0]
        if len(xs) < 3:
            continue
        # minimise Σ ((a*x1 + b*x2)/y - 1)^2  → linear normal equations in (a,b)
        s11 = sum((x1 / y) ** 2 for x1, x2, y in xs)
        s12 = sum((x1 / y) * (x2 / y) for x1, x2, y in xs)
        s22 = sum((x2 / y) ** 2 for x1, x2, y in xs)
        r1 = sum(x1 / y for x1, x2, y in xs)
        r2 = sum(x2 / y for x1, x2, y in xs)
        det = s11 * s22 - s12 * s12
        if abs(det) < 1e-30:
            continue
        a = (r1 * s22 - r2 * s12) / det
        b = (r2 * s11 - r1 * s12) / det
        err = max(abs((a * x1 + b * x2) / y - 1) for x1, x2, y in xs)
        x1m, x2m, ym = xs[-1]
        print(f"{h:>14} {a*1e6:>14.1f} {b*1e6:>14.3f} {err:>13.1%} {b*x2m/(a*x1m+b*x2m):>18.0%}")
    print("  (a is in ns per ACTIVATION element, b in ns per WEIGHT element;"
          "\n   'weight share' = fraction of the fitted cost that the weight term carries at d_max)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bench_logs/dscale")
