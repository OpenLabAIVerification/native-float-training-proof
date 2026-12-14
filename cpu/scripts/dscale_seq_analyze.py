#!/usr/bin/env python3
"""M0-B discriminating experiment: per-activation-element cost vs SEQ at fixed d.

To analyze the historical sweep at
`full_zkp_training@fc272c72:cpu/bench_logs/dscale_seq`, pass the directory
containing the archived logs as the first argument.

If the per-activation-element cost rise seen in the d-sweep comes from the prover
paying per WEIGHT element (O(d^2) work amortised over only `seq` tokens), then at
fixed d the same per-activation-element cost must FALL ~1/seq. If instead the
prover were genuinely super-linear in tensor elements, it would not.
"""
import sys
import math
import glob
import importlib.util
from collections import defaultdict

spec = importlib.util.spec_from_file_location("dsa", __file__.replace("_seq_analyze", "_analyze"))
dsa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dsa)


def main(logdir):
    rows = [r for r in (dsa.parse_log(p) for p in sorted(glob.glob(f"{logdir}/s*_rep*.log"))) if r]
    if not rows:
        sys.exit(f"no parsable runs in {logdir}")
    bys = defaultdict(list)
    for r in rows:
        bys[r["seq"]].append(r)
    ss = sorted(bys)
    d = rows[0]["d_model"]
    L = rows[0]["layers"]

    def mn(s, k):
        return min(r[k] for r in bys[s])

    def st(s, n):
        return min(r["stage_ms"].get(n, (0.0, 0))[0] for r in bys[s])

    print(f"d={int(d)}, L={int(L)}, vocab={int(rows[0]['vocab'])}, d_head={int(rows[0]['d_head'])}; "
          f"min over {len(bys[ss[0]])} rounds")
    print(f"\n{'seq':>5} {'N_res':>8} {'wit':>9} {'prove':>9} {'lay.prv':>9} {'verify':>9} {'commit':>9} {'open':>8}")
    for s in ss:
        lay = st(s, "train.attn") + st(s, "train.mlp")
        print(f"{int(s):>5} {int(L*s*d):>8} {mn(s,'witness_ms'):>9.1f} {mn(s,'prove_ms'):>9.1f} {lay:>9.1f} "
              f"{mn(s,'verify_ms'):>9.1f} {mn(s,'commit_ms'):>9.1f} {mn(s,'open_ms'):>8.1f}")

    keys = [("wit", "witness_ms"), ("prove", "prove_ms"), ("lay.prv", None),
            ("verify", "verify_ms"), ("commit", "commit_ms"), ("open", "open_ms")]
    print("\nper activation element (ns/elem), N_res = L*seq*d:")
    print(f"{'seq':>5} " + " ".join(f"{k:>10}" for k, _ in keys))
    series = defaultdict(list)
    for s in ss:
        n = L * s * d
        vals = []
        for k, f in keys:
            v = (st(s, "train.attn") + st(s, "train.mlp")) if f is None else mn(s, f)
            vals.append(v)
            series[k].append((s, v * 1e6 / n))
        print(f"{int(s):>5} " + " ".join(f"{v*1e6/n:>10.1f}" for v in vals))

    print("\nlog-log slope of per-activation-element cost vs seq (weight side amortising => negative):")
    for k, _ in keys:
        pts = series[k]
        print(f"  {k:>8}: {dsa.slope([p[0] for p in pts], [p[1] for p in pts]):+.2f}")

    print(f"\nleaf prove stages: growth seq {int(ss[0])} -> {int(ss[-1])}; exponent 1.0 = pure per-token, 0.0 = pure per-weight")
    names = set()
    for s in ss:
        for r in bys[s]:
            names |= set(r["stage_ms"])
    ratio = ss[-1] / ss[0]
    out = []
    for n in sorted(names - dsa.COMPOSITE):
        b, a = st(ss[-1], n), st(ss[0], n)
        if b <= 0 or a <= 0:
            continue
        out.append((b, n, a, math.log(b / a) / math.log(ratio)))
    out.sort(reverse=True)
    print(f"{'stage':>26} {'ms@seqmax':>10} {'ms@seqmin':>10} {'seq^a':>7}")
    for b, n, a, e in out[:18]:
        print(f"{n:>26} {b:>10.1f} {a:>10.1f} {e:>7.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bench_logs/dscale_seq")
