#!/usr/bin/env bash
# --strict SASS taint, standalone KAT and 4/4 compute-sanitizer for every
# cuda/tv/*.cu kernel file. Author: Deepak Buddha.
#
# Pod mode (runs nvcc: a tv-* GPU pod only, never the Mac):
#   tv_taint_all_cuda.sh [--src DIR] [--work DIR] [--only a.cu,b.cu]
#       [--skip a.cu,b.cu] [--phase all|taint|kat] [--forms lib,prod]
#       [--tools memcheck,synccheck,racecheck,initcheck] [--jobs N]
#       [--san-jobs N] [--timeout S] [--label TEXT]
#   --src   tree with cuda/ and scripts/tv/ (read only; default
#           ./prover). It is copied to WORK/tree first, so the
#           run is pinned to 1 snapshot (G-BINARY-PIN: SHA-256 of every input).
#   --work  output dir; must sit under /scratch/tv/w3e_gates/ or
#           /scratch/tv/wave4_gates/ (default /scratch/tv/w3e_gates/taint_<UTC>).
#   Forms: lib  = nvcc -O3 -std=c++17 -arch=sm_90 -Icuda -cubin (author form)
#          prod = the build.rs flags: -gencode sm_90, --pre-include devpool.h,
#                 -DFASR_E3_PTX=1, --device-c (the SASS the binary links)
#
# Local modes (no nvcc):
#   tv_taint_all_cuda.sh --parse-check [--src DIR]
#       derive the --sig plan of every kernel file from source alone
#   tv_taint_all_cuda.sh --remote HOST [pod-mode options]
#       push this script to HOST, start it detached, print WORK and END path
#   tv_taint_all_cuda.sh --pull HOST WORK OUTDIR
#       copy WORK/taint and WORK/sanitizer to OUTDIR/taint, OUTDIR/sanitizer
#
# Sig rows (secret sources of sass_taint.py): the author rows in the first 200
# lines of each .cu ('--sig' comments) win. Every kernel no author row
# covers gets a derived row: each pointer parameter (and each pointer field of
# a by-value struct) is secret, scalars are public, offsets from the cubin
# ELF EIATTR_KPARAM_INFO. A pointer is public only by an entry in PUBLIC_PTRS
# below, with its ruling. A kernel whose layout cannot be derived gets every
# 8-byte parameter word as secret (auto-max). A kernel with no secret source
# is listed (public-only or none), never silently skipped.
#
# Gates (fail closed; a count of 0 is a FAIL):
#   taint  positive control (a planted secret branch and a planted secret index
#          must FAIL --strict, a clean kernel must PASS) and sass_taint
#          --self-test; per file: build, coverage (every kernel in the SASS has
#          a row or a listed no-secret reason), TAINT_PASS under --strict,
#          0 stack, 0 local, 0 LDL/STL.
#   kat    each standalone harness prints its PASS line and a count above 0.
#   san    sanitize.sh --control sm_90 (4 planted bugs caught); per harness and
#          tool: a summary line with 0 errors (racecheck: 0 hazards), exit 0,
#          the harness PASS line and a count above 0.
# Last line: TV_TAINT_ALL PASS|FAIL ...; WORK/taint_all.END holds the rc.
set -uo pipefail

SCRIPT_PATH=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
SRC=./prover
WORK=""
ONLY=""
SKIP=""
PHASE=all
FORMS="lib,prod"
TOOLS="memcheck,synccheck,racecheck,initcheck"
JOBS=8
SAN_JOBS=8
TMO=3600
LABEL=""
MODE=pod
PASS_ARGS=()

# file.cu|comma list of public pointer names|ruling
PUBLIC_PTRS=(
  "scatter_add.cu|ids,keys,tok_sorted|ruling 2(a): public token ids for M1/M2 under D23; oblivious form owed (TV-C14)"
)

# key|kernel file|build|kat args|san args|pass ERE|count ERE (1 group)
# build: pair:<harness.cu> (harness + kernel), single:<harness.cu>
# (harness includes the kernel), macro:<MACRO> (kernel file with -DMACRO),
# none:<why> (not runnable here: reported, never a pass).
SPECS=(
  "bwd_dsilu|bwd_dsilu.cu|pair:bwd_dsilu_harness.cu|-|-|TV_BWD_DSILU_GATE PASS|checked_elements=([0-9]+)"
  "rope_vjp|rope_vjp.cu|pair:rope_vjp_harness.cu|-|-|TV_ROPE_VJP_GATE PASS|checked_elements=([0-9]+)"
  "ce_grad|ce_grad.cu|pair:ce_grad_harness.cu|-|-|TV_CE_GRAD_KAT PASS|checks_ok=([0-9]+)"
  "scatter_add|scatter_add.cu|pair:scatter_add_harness.cu|-|-|TV_SCATTER_ADD_KAT PASS|checks_ok=([0-9]+)"
  "fp32_rne|fp32_rne.cu|pair:fp32_rne_harness.cu|-|20000|TV_FP32_RNE_HARNESS PASS|checked_elements=([0-9]+)"
  "scale_a17|scale_a17.cu|macro:TV_SCALE_A17_HARNESS|-|san|TV_SCALE_A17_KAT PASS|checks_ok=([0-9]+)"
  "recast_a11|recast_a11.cu|macro:TV_RECAST_A11_MAIN|-|--quick|TV_RECAST_A11_KAT PASS|checks_ok=([0-9]+)"
  "bwd_norm_b3|bwd_norm_b3.cu|macro:TV_BWD_NORM_B3_MAIN|-|--no-plant --no-exhaustive|TV_BWD_NORM_B3_KAT PASS|checks_ok=([0-9]+)"
  "bwd_cast_b3|bwd_cast_b3.cu|macro:TV_BWD_CAST_B3_MAIN|full --skip-bench|san --skip-bench --no-plant|TV_BWD_CAST_B3_KAT PASS|checks_ok=([0-9]+)"
  "bwd_o2_cast_y|bwd_o2_cast_y.cu|macro:TV_BWD_O2_CAST_Y_MAIN|--skip-bench|--skip-bench|O2_CAST_Y PASS|checks_ok=([0-9]+)"
  "bwd_otail_lin|bwd_otail_lin.cu|macro:TV_BWD_OTAIL_LIN_MAIN|kat|san|TV_BWD_OTAIL_LIN_KAT PASS|checks_ok=([0-9]+)"
  "b3_bzc_gpu|b3_bzc_gpu.cu|macro:TV_B3_BZC_MAIN|kat|kat 1 --no-plant|KAT_PASS [0-9]+/|KAT_PASS ([0-9]+)/"
  "deg5_zc|deg5_zc.cu|macro:TV_DEG5_ZC_MAIN|san|san|TV_DEG5_ZC_KAT PASS|checks_ok=([0-9]+)"
  "rg_table|rg_table.cu|macro:TV_RG_TABLE_MAIN|selftest|selftest --no-plant|TV_RG_TABLE PASS|checks_ok=([0-9]+)"
  "a17_pack|opt_lean_pack.cu|macro:TV_A17_PACK_MAIN|-|-|TV_A17_PACK_KAT PASS|checks_ok=([0-9]+)"
  "opt_lean_pack|opt_lean_pack.cu|none:needs ol_kat.bin from the Rust reference (absent on the pod)|-|-|TV_OPT_LEAN_PACK_KAT PASS|checks_ok=([0-9]+)"
  "b3_bwd_wit|b3_bwd_wit.cu|macro:TV_B3_BWD_WIT_MAIN|-|-|B3_BWD_WIT_KAT PASS|checks=([0-9]+)"
)

usage() { sed -n '2,45p' "$SCRIPT_PATH"; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --src) SRC=$2; shift 2;;
    --work) WORK=$2; shift 2;;
    --only) ONLY=$2; shift 2;;
    --skip) SKIP=$2; shift 2;;
    --phase) PHASE=$2; shift 2;;
    --forms) FORMS=$2; shift 2;;
    --tools) TOOLS=$2; shift 2;;
    --jobs) JOBS=$2; shift 2;;
    --san-jobs) SAN_JOBS=$2; shift 2;;
    --timeout) TMO=$2; shift 2;;
    --label) LABEL=$2; shift 2;;
    --parse-check) MODE=parse; shift;;
    -h|--help) usage;;
    *) echo "unknown option: $1" >&2; usage;;
  esac
done

case "$PHASE" in all|taint|kat) ;; *) echo "bad --phase $PHASE" >&2; exit 2;; esac

in_list() { # in_list <item> <comma list>
  case ",$2," in *",$1,"*) return 0;; esac
  return 1
}

public_for() { # public_for <file.cu>: comma list of public pointer names
  local e
  for e in "${PUBLIC_PTRS[@]}"; do
    [ "${e%%|*}" = "$1" ] && { e=${e#*|}; echo "${e%%|*}"; return; }
  done
  echo ""
}

# ---------------------------------------------------------------- helper.py
write_helper() { # write_helper <path>
cat > "$1" <<'PYEOF'
#!/usr/bin/env python3
"""Sig derivation and summaries for tv_taint_all_cuda.sh. Author: Deepak Buddha."""
import argparse
import json
import os
import re
import subprocess
import sys

PARAM_BASE = 0x210
HDR_LINES = 200
HDR_SIG_RE = re.compile(r"""--sig\s+(['"])(.+?)\1""")
PLACEHOLDER_RE = re.compile(r"<(\d+)\s+words?,\s*(0x[0-9a-fA-F]+)\s+to\s+(0x[0-9a-fA-F]+)\s+step\s+(\d+)[^>]*>")
FN_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
ELF_SEC_RE = re.compile(r"^\s*\.nv\.info\.(\S+)\s*$")
KPARAM_RE = re.compile(r"Ordinal\s*:\s*0x([0-9a-fA-F]+)\s+Offset\s*:\s*0x([0-9a-fA-F]+)\s+Size\s*:\s*0x([0-9a-fA-F]+)")
RES_FN_RE = re.compile(r"^\s*Function\s+(\S+?):\s*$")
RES_RE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")
NOT_NAMES = {"__launch_bounds__", "__attribute__", "__declspec", "alignas", "__maxnreg__", "__cluster_dims__"}
SCALAR = {
    "uint64_t": 8, "int64_t": 8, "size_t": 8, "ptrdiff_t": 8, "long long": 8, "unsigned long long": 8,
    "long long int": 8, "unsigned long long int": 8, "long": 8, "unsigned long": 8, "double": 8,
    "uint32_t": 4, "int32_t": 4, "int": 4, "unsigned": 4, "unsigned int": 4, "float": 4,
    "uint16_t": 2, "int16_t": 2, "short": 2, "unsigned short": 2,
    "uint8_t": 1, "int8_t": 1, "char": 1, "unsigned char": 1, "signed char": 1, "bool": 1,
}
QUALS = ("const", "volatile", "__restrict__", "__restrict", "restrict", "__grid_constant__", "struct", "static",
         "register", "__device__")


def strip_comments(t):
    t = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), t, flags=re.S)
    return re.sub(r"//[^\n]*", "", t)


def header_rows(text):
    rows = []
    for line in text.splitlines()[:HDR_LINES]:
        s = line.strip()
        if not s.startswith("//"):
            continue
        for m in HDR_SIG_RE.finditer(s):
            row = m.group(2)
            pm = PLACEHOLDER_RE.search(row)
            if pm:
                n, a, b, st = int(pm.group(1)), int(pm.group(2), 16), int(pm.group(3), 16), int(pm.group(4))
                offs = list(range(a, b + 1, st))
                if len(offs) != n:
                    raise SystemExit(f"DERIVE_FAIL placeholder count {len(offs)} != {n} in {row!r}")
                row = row[:pm.start()] + ",".join(hex(o) for o in offs) + row[pm.end():]
            rows.append(row)
    return rows


def split_top(s, sep=","):
    out, depth, cur = [], 0, []
    for c in s:
        if c in "(<[{":
            depth += 1
        elif c in ")>]}":
            depth -= 1
        if c == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    if "".join(cur).strip():
        out.append("".join(cur))
    return [x.strip() for x in out if x.strip()]


def calls_in(decl):
    """[(ident, inner)] for each identifier followed by a parenthesized group at depth 0."""
    out, i, n = [], 0, len(decl)
    while i < n:
        m = re.compile(r"([A-Za-z_]\w*)\s*\(").search(decl, i)
        if not m:
            break
        j, depth = m.end(), 1
        while j < n and depth:
            if decl[j] == "(":
                depth += 1
            elif decl[j] == ")":
                depth -= 1
            j += 1
        out.append((m.group(1), decl[m.end():j - 1]))
        i = j
    return out


def parse_param(p):
    p = re.sub(r"=.*$", "", p).strip()
    ptr = "*" in p or "[" in p or "&" in p
    p2 = re.sub(r"\[[^\]]*\]", "", p).replace("*", " * ").replace("&", " & ")
    toks = [t for t in p2.split() if t not in QUALS]
    name = ""
    if len(toks) >= 2 and re.match(r"^[A-Za-z_]\w*$", toks[-1]) and toks[-1] not in SCALAR and toks[-1] not in ("*", "&"):
        name = toks[-1]
        toks = toks[:-1]
    typ = " ".join(t for t in toks if t not in ("*", "&"))
    return {"type": typ, "name": name, "ptr": ptr}


def kernel_decls(src):
    """base name -> list of param lists, from every __global__ declaration."""
    out = {}
    for m in re.finditer(r"__global__", src):
        i = m.end()
        j, depth = i, 0
        while j < len(src):
            c = src[j]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c in "{;" and depth == 0:
                break
            j += 1
        cands = [(nm, inner) for nm, inner in calls_in(src[i:j]) if nm not in NOT_NAMES]
        if not cands:
            continue
        nm, inner = cands[-1]
        params = [] if inner.strip() in ("", "void") else [parse_param(x) for x in split_top(inner)]
        out.setdefault(nm, []).append(params)
    return out


def typedefs(src):
    td = {}
    for m in re.finditer(r"\btypedef\s+([^;{}()]+?)\s+([A-Za-z_]\w*)\s*;", src):
        td[m.group(2)] = m.group(1).strip()
    for m in re.finditer(r"\busing\s+([A-Za-z_]\w*)\s*=\s*([^;{}()]+?)\s*;", src):
        td[m.group(1)] = m.group(2).strip()
    return td


def structs(src):
    st = {}
    for m in re.finditer(r"\bstruct\s+(?:__align__\(\d+\)\s+|alignas\(\d+\)\s+)?([A-Za-z_]\w*)\s*\{", src):
        i, depth = m.end(), 1
        j = i
        while j < len(src) and depth:
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
            j += 1
        st[m.group(1)] = src[i:j - 1]
    return st


INT_EXPR_RE = re.compile(r"(\s*(0[xX][0-9a-fA-F]+|\d+|<<|>>|[-+*/%()&|~^])\s*)+")


def split_paren(s):
    out, depth, cur = [], 0, []
    for c in s:
        depth += (c == "(") - (c == ")")
        if c == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    out.append("".join(cur))
    return [x for x in out if x.strip()]


def consts(src):
    raw = {}
    for pat in (r"\bconstexpr\s+[\w\s:]*?\b([A-Za-z_]\w*)\s*=\s*([^;{}]+);",
                r"\bstatic\s+const\s+[\w\s:]*?\b([A-Za-z_]\w*)\s*=\s*([^;{}]+);",
                r"(?m)^\s*#\s*define\s+([A-Za-z_]\w*)[ \t]+([^\n]+)$"):
        for m in re.finditer(pat, src):
            parts = split_paren(m.group(2)) if not pat.startswith("(?m)") else [m.group(2)]
            raw.setdefault(m.group(1), parts[0].strip() if parts else "")
            for extra in parts[1:]:
                if "=" in extra:
                    k, v = extra.split("=", 1)
                    raw.setdefault(k.strip(), v.strip())
    for m in re.finditer(r"\benum\b[^{;]*\{([^}]*)\}", src):
        for item in m.group(1).split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                raw.setdefault(k.strip(), v.strip())
    return raw


class Layout:
    def __init__(self, src):
        self.td = typedefs(src)
        self.st = structs(src)
        self.raw = consts(src)
        self.cv = {}

    def eval_int(self, e, depth=0):
        if depth > 8:
            return None
        e = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", e.strip())
        e = re.sub(r"\(\s*(?:unsigned|signed|int|long|short|char|size_t|u?int\d+_t|u\d+|\s)+\)", "", e)
        e = re.sub(r"\bstatic_cast<[^>]*>", "", e)

        def sub(m):
            nm = m.group(0)
            if nm not in self.cv and nm in self.raw:
                self.cv[nm] = self.eval_int(self.raw[nm], depth + 1)
            v = self.cv.get(nm)
            return str(v) if v is not None else nm
        e = re.sub(r"\b(?!0[xX])[A-Za-z_]\w*", sub, e)
        if not INT_EXPR_RE.fullmatch(e):
            return None
        try:
            return int(eval(e.replace("/", "//"), {"__builtins__": {}}, {}))
        except Exception:
            return None

    def resolve(self, t):
        seen = 0
        t = " ".join(x for x in t.split() if x not in QUALS)
        while t in self.td and seen < 16:
            t = " ".join(x for x in self.td[t].split() if x not in QUALS)
            seen += 1
        return t.replace("std::", "")

    def size_align(self, t, ptr):
        if ptr:
            return 8, 8
        r = self.resolve(t)
        if r.endswith("*"):
            return 8, 8
        if r in SCALAR:
            return SCALAR[r], SCALAR[r]
        if r in self.st:
            fields = self.fields(r)
            if fields is None:
                return None
            size = align = 1
            for f in fields:
                size = max(size, f["off"] + f["size"])
                align = max(align, f["align"])
            return (size + align - 1) // align * align, align
        return None

    def fields(self, sname, depth=0):
        """Flat list of leaf fields {off, size, align, ptr, name} or None."""
        if depth > 8 or sname not in self.st:
            return None
        body = strip_comments(self.st[sname])
        out, off = [], 0
        for decl in split_top(body, ";"):
            decl = decl.strip()
            if not decl or decl.startswith("#"):
                continue
            if "(" in decl or "{" in decl or decl.startswith("static"):
                # a member function or a static can hide a field after it
                return None
            decl = re.sub(r"\s*=\s*[^,]+", "", decl)
            parts = split_top(decl, ",")
            first = parse_param(parts[0])
            base_t = first["type"]
            names = [parts[0]] + [base_t + " " + x for x in parts[1:]]
            for nd in names:
                p = parse_param(nd)
                arr = 1
                for a in re.findall(r"\[([^\]]+)\]", nd):
                    v = self.eval_int(a)
                    if v is None or v <= 0:
                        return None
                    arr *= v
                ptr = "*" in nd
                sa = self.size_align(p["type"], ptr)
                if sa is None:
                    return None
                sz, al = sa
                off = (off + al - 1) // al * al
                r = self.resolve(p["type"])
                if not ptr and r in self.st:
                    sub = self.fields(r, depth + 1)
                    if sub is None:
                        return None
                    for k in range(arr):
                        for f in sub:
                            out.append(dict(f, off=off + k * sz + f["off"], name=p["name"] + "." + f["name"]))
                else:
                    for k in range(arr):
                        out.append({"off": off + k * sz, "size": sz, "align": al, "ptr": ptr, "name": p["name"]})
                off += sz * arr
        return out


NV_STATIC_RE = re.compile(r"^__nv_static_\d+__.*?_(_Z\w+)$")


def demangle(names):
    """A --device-c build prefixes a static kernel with __nv_static_<n>__<hash>_<file>_<hash>_."""
    core = {n: (NV_STATIC_RE.match(n).group(1) if NV_STATIC_RE.match(n) else n) for n in names}
    mangled = sorted({c for c in core.values() if c.startswith("_Z")})
    dem = {}
    if mangled:
        tool = "cu++filt" if subprocess.run(["which", "cu++filt"], capture_output=True).returncode == 0 else "c++filt"
        r = subprocess.run([tool], input="\n".join(mangled) + "\n", capture_output=True, text=True)
        for a, b in zip(mangled, r.stdout.splitlines()):
            dem[a] = b.strip()
    return {n: dem.get(core[n], core[n]) for n in names}


def dem_base_and_types(d):
    if "(" not in d:
        return d, None
    depth, k = 0, None
    for i, c in enumerate(d):
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif c == "(" and depth == 0:
            k = i
            break
    if k is None:
        return d, None
    head, rest = d[:k], d[k + 1:]
    depth, e = 1, None
    for i, c in enumerate(rest):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                e = i
                break
    inner = rest[:e] if e is not None else rest
    head = re.sub(r"<.*>$", "", head.strip())
    base = head.split()[-1].split("::")[-1] if head.split() else head
    types = [] if inner.strip() in ("", "void") else split_top(inner)
    return base, types


def parse_elf(text):
    out, cur = {}, None
    for line in text.splitlines():
        m = ELF_SEC_RE.match(line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, [])
            continue
        if cur is None:
            continue
        m = KPARAM_RE.search(line)
        if m:
            out[cur].append((int(m.group(1), 16), int(m.group(2), 16), int(m.group(3), 16)))
    return {k: sorted(set(v)) for k, v in out.items()}


def Sig_offsets(row):
    out = []
    for part in filter(None, row.partition(":")[2].split(";")):
        k, _, v = part.partition("=")
        if k.strip() == "ptr":
            out += [int(x, 0) for x in v.split(",") if x.strip()]
    return out


def first_match(rows, name):
    for i, r in enumerate(rows):
        if r.split(":", 1)[0] in name:
            return i
    return None


def cmd_derive(a):
    text = open(a.cu).read()
    src = strip_comments(text)
    sass = open(a.sass).read()
    kernels = []
    for line in sass.splitlines():
        m = FN_RE.match(line)
        if m and m.group(1) not in kernels:
            kernels.append(m.group(1))
    elf = parse_elf(open(a.elf).read()) if a.elf else {}
    public = {x for x in (a.public or "").split(",") if x}
    hdr = header_rows(text)
    decls = kernel_decls(src)
    lay = Layout(src)
    dem = demangle(kernels)
    plan, auto_rows = [], []
    for k in kernels:
        hi = first_match(hdr, k)
        base, dtypes = dem_base_and_types(dem[k])
        ent = {"kernel": k, "demangled": dem[k], "base": base}
        kp = elf.get(k, [])
        cands = decls.get(base, [])
        n = len(kp) if kp else (len(dtypes) if dtypes is not None else None)
        chosen = None
        for c in cands:
            if n is None or len(c) == n:
                if dtypes is not None and len(dtypes) == len(c):
                    if all(("*" in dt or "&" in dt) == p["ptr"] for dt, p in zip(dtypes, c)):
                        chosen = c
                        break
                elif chosen is None:
                    chosen = c
        params = []
        if dtypes is not None:
            for i, dt in enumerate(dtypes):
                nm = chosen[i]["name"] if chosen and i < len(chosen) else ""
                st = chosen[i]["type"] if chosen and i < len(chosen) else re.sub(r"[*&]|\bconst\b", "", dt).strip()
                params.append({"type": st, "name": nm, "ptr": "*" in dt or "&" in dt})
        elif chosen is not None:
            params = chosen
        ptr, pub, why = [], [], ""
        mode = "auto"
        if not kp and dtypes == [] or not kp and chosen == [] and dtypes is None:
            pass
        elif not kp or (params and len(params) != len(kp)) or (not params and kp):
            mode = "auto-max"
            why = f"layout not derived (elf={len(kp)} src={len(params)})"
            if kp:
                for _, off, size in kp:
                    for w in range(0, size - size % 8 if size >= 8 else 0, 8):
                        ptr.append(PARAM_BASE + off + w)
            else:
                offs = sorted({int(x, 16) for x in re.findall(r"c\[0x0\]\[0x([0-9a-fA-F]+)\]", sass)})
                ptr = [o for o in offs if o >= PARAM_BASE and o % 8 == 0]
        else:
            for (ordn, off, size), p in zip(kp, params):
                if p["ptr"] and size == 8:
                    if p["name"] in public:
                        pub.append(p["name"])
                    else:
                        ptr.append(PARAM_BASE + off)
                elif size > 8 or lay.resolve(p["type"]) in lay.st:
                    fl = lay.fields(lay.resolve(p["type"]))
                    sa = lay.size_align(p["type"], False) if fl is not None else None
                    if fl is None or sa is None or sa[0] != size:
                        mode = "auto-max"
                        why = f"struct {p['type']} layout not derived (elf size {size})"
                        ptr += [PARAM_BASE + off + w for w in range(0, size - size % 8, 8)]
                    else:
                        for f in fl:
                            if f["ptr"]:
                                if f["name"].split(".")[-1] in public:
                                    pub.append(f["name"])
                                else:
                                    ptr.append(PARAM_BASE + off + f["off"])
        ptr = sorted(set(ptr))
        ent.update(params=[(p["type"] + ("*" if p["ptr"] else ""), p["name"]) for p in params])
        if hi is not None:
            hptr = set(Sig_offsets(hdr[hi]))
            ent.update(src="hdr", row=hdr[hi], auto_ptr=[hex(x) for x in ptr],
                       auto_ptr_not_in_hdr=[hex(x) for x in ptr if x not in hptr])
        else:
            ent.update(src=mode, ptr=[hex(x) for x in ptr], public=pub, why=why)
            if not ptr:
                ent["src"] = "public-only" if pub else "none"
            else:
                ent["row"] = k + ":ptr=" + ",".join(hex(x) for x in ptr)
                auto_rows.append(ent["row"])
        plan.append(ent)
    auto_rows.sort(key=lambda r: -len(r.split(":", 1)[0]))
    rows = hdr + auto_rows
    bad = []
    for ent in plan:
        i = first_match(rows, ent["kernel"])
        ent["checked"] = i is not None
        if "row" not in ent:
            if i is not None:
                ent["note"] = "matched by a row of another kernel: checked with it"
            continue
        if i is None or rows[i] != ent["row"]:
            bad.append(ent["kernel"])
    with open(a.sigs, "w") as f:
        for r in rows:
            f.write(r + "\n")
    cov = {s: sum(1 for e in plan if e["src"] == s) for s in ("hdr", "auto", "auto-max", "public-only", "none")}
    with open(a.plan, "w") as f:
        f.write(f"# sig plan for {os.path.basename(a.cu)}: kernels={len(kernels)} " +
                " ".join(f"{k}={v}" for k, v in cov.items()) + f" hdr_rows={len(hdr)} public={sorted(public)}\n")
        for e in plan:
            f.write(json.dumps(e, sort_keys=True) + "\n")
    if bad:
        print(f"DERIVE_FAIL row order picks the wrong row for {bad}")
        return 1
    if not kernels:
        print("DERIVE_FAIL no kernel in the SASS")
        return 1
    print(f"DERIVE_OK kernels={len(kernels)} " + " ".join(f"{k}={v}" for k, v in cov.items()))
    return 0


def cmd_parse_check(a):
    rc = 0
    for cu in a.cu:
        text = open(cu).read()
        src = strip_comments(text)
        hdr = header_rows(text)
        decls = kernel_decls(src)
        lay = Layout(src)
        print(f"FILE {os.path.basename(cu)} hdr_rows={len(hdr)} global_decls={sum(len(v) for v in decls.values())}")
        for r in hdr:
            print(f"  HDR {r}")
        for nm, lists in decls.items():
            for ps in lists:
                desc = []
                for p in ps:
                    r = lay.resolve(p["type"])
                    if p["ptr"]:
                        desc.append(f"*{p['name'] or '?'}")
                    elif r in lay.st:
                        fl = lay.fields(r)
                        if fl is None:
                            desc.append(f"{{{r}:UNDERIVED}}")
                            rc = 1
                        else:
                            desc.append("{" + r + ":" + ",".join("*" + f["name"] for f in fl if f["ptr"]) + "}")
                    else:
                        desc.append(p["name"] or r)
                print(f"  KERNEL {nm}({', '.join(desc)})")
    return rc


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_sum_taint(a):
    lines, ok_all, nfile = [], True, 0
    tk = ti = 0
    hdr = "file | form | cu_sha256 | obj_sha256 | kernels sass/checked (hdr,auto,max,pub,none) | insns | " \
          "b/s/i/g/v/u/d | taint | maxreg stack local ldl_stl | verdict"
    lines.append(hdr)
    for form in a.forms.split(","):
        d = os.path.join(a.work, "taint", form)
        if not os.path.isdir(d):
            continue
        for cu in a.files:
            k = cu[:-3]
            res = os.path.join(d, k + ".result")
            r = json.load(open(res)) if os.path.exists(res) else {"verdict": "MISSING"}
            nfile += 1
            ok = r.get("verdict") == "PASS"
            ok_all &= ok
            tk += r.get("checked", 0)
            ti += r.get("insns", 0)
            lines.append(" | ".join(str(x) for x in [
                cu, form, r.get("cu_sha256", "-")[:16], r.get("obj_sha256", "-")[:16],
                f"{r.get('kernels', 0)}/{r.get('checked', 0)} ({r.get('cov', '-')})", r.get("insns", 0),
                r.get("counts", "-"), r.get("taint", "-"),
                f"{r.get('maxreg', '-')} {r.get('stack', '-')} {r.get('local', '-')} {r.get('ldl_stl', '-')}",
                r.get("verdict", "-") + (" " + r["why"] if r.get("why") else "")]))
    lines.append(f"TV_TAINT_SWEEP {'PASS' if ok_all and nfile else 'FAIL'} rows={nfile} kernels_checked={tk} insns={ti}")
    open(os.path.join(a.work, "taint", "SUMMARY_TAINT.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ok_all and nfile else 1


def cmd_result(a):
    """Fold 1 file's build, plan, taint and resource logs into 1 JSON result."""
    r = {"file": os.path.basename(a.cu), "form": a.form, "cu_sha256": sha(a.cu)}
    if not os.path.exists(a.obj):
        r.update(verdict="FAIL", why="build failed")
        json.dump(r, open(a.out, "w"))
        return 1
    r["obj_sha256"] = sha(a.obj)
    plan = [json.loads(x) for x in open(a.plan).read().splitlines()[1:]] if os.path.exists(a.plan) else []
    cov = {s: sum(1 for e in plan if e["src"] == s) for s in ("hdr", "auto", "auto-max", "public-only", "none")}
    r["kernels"] = len(plan)
    r["checked"] = sum(1 for e in plan if e.get("checked"))
    r["hdr_gaps"] = sum(len(e.get("auto_ptr_not_in_hdr", [])) for e in plan)
    r["cov"] = ",".join(str(cov[s]) for s in ("hdr", "auto", "auto-max", "public-only", "none"))
    t = open(a.taint).read() if os.path.exists(a.taint) else ""
    tl = [x for x in t.splitlines() if x.startswith("TAINT kernel=")]
    last = [x for x in t.splitlines() if x.startswith(("TAINT_PASS", "TAINT_FAIL"))]
    r["taint"] = (last[-1].split()[0] if last else "NO_TAINT_LINE")
    m = re.search(r"insns=(\d+)\s+branch=(\d+) spill=(\d+) index=(\d+) guard=(\d+) varlat=(\d+) unresolved=(\d+) undecoded=(\d+)",
                  last[-1] if last else "")
    if m:
        r["insns"] = int(m.group(1))
        r["counts"] = "/".join(m.group(i) for i in range(2, 9))
    res = open(a.res).read() if os.path.exists(a.res) else ""
    regs = [(int(x[0]), int(x[1]), int(x[3])) for x in RES_RE.findall(res)]
    r["maxreg"] = max((x[0] for x in regs), default=-1)
    r["stack"] = sum(x[1] for x in regs)
    r["local"] = sum(x[2] for x in regs)
    sass = open(a.sass).read() if os.path.exists(a.sass) else ""
    r["ldl_stl"] = len(re.findall(r"\b(?:LDL|STL)(?:\.[A-Z0-9]+)*\s", sass))
    why, note = [], []
    if r["taint"] != "TAINT_PASS":
        why.append(r["taint"])
    if len(tl) != r["checked"]:
        why.append(f"taint lines {len(tl)} != checked {r['checked']}")
    if r["checked"] == 0:
        why.append("0 kernels checked")
    if r["stack"] or r["local"] or r["ldl_stl"]:
        why.append("stack/local/LDL-STL nonzero")
    if cov["auto-max"]:
        note.append(f"{cov['auto-max']} auto-max rows (every param word secret)")
    if r["hdr_gaps"]:
        note.append(f"author rows leave {r['hdr_gaps']} pointer words public")
    r["verdict"] = "FAIL" if why else "PASS"
    if why or note:
        r["why"] = "; ".join(why + note)
    json.dump(r, open(a.out, "w"))
    return 0 if r["verdict"] == "PASS" else 1


def sum_count(log, ere):
    m = None
    for m2 in re.finditer(ere, log):
        m = m2
    return int(m.group(1)) if m else None


def san_errors(tool, log):
    if tool == "racecheck":
        m = re.findall(r"RACECHECK SUMMARY: (\d+) hazards? displayed \((\d+) errors?, (\d+) warnings?\)", log)
        return int(m[-1][0]) if m else None
    m = re.findall(r"ERROR SUMMARY: (\d+) errors?", log)
    return int(m[-1]) if m else None


def cmd_sum_san(a):
    d = os.path.join(a.work, "sanitizer")
    tools = a.tools.split(",")
    lines = ["key | file | cu_sha256 | bin_sha256 | kat (count) | " + " | ".join(tools) + " | verdict"]
    ok_all, nrow, nsan = True, 0, 0
    for spec in a.spec:
        key, cu, build, _, _, pass_re, count_re = spec.split("|")
        nrow += 1
        cu_path = os.path.join(a.work, "tree", "cuda", "tv", cu)
        cs = sha(cu_path) if os.path.exists(cu_path) else "-"
        if build.startswith("none:"):
            lines.append(f"{key} | {cu} | {cs[:16]} | - | NOT_RUN ({build[5:]}) | " + " | ".join("-" for _ in tools) + " | NOT_RUN")
            continue
        binp = os.path.join(a.work, "build", "kat", key)
        bs = sha(binp) if os.path.exists(binp) else "-"
        kl = os.path.join(d, key + ".kat.log")
        kt = open(kl, errors="replace").read() if os.path.exists(kl) else ""
        kc = sum_count(kt, count_re)
        kexit = re.findall(r"^EXIT: (\d+)", kt, re.M)
        kat_ok = bool(re.search(pass_re, kt)) and kc is not None and kc > 0 and kexit and kexit[-1] == "0"
        cells, ok = [], kat_ok and bs != "-"
        for t in tools:
            lp = os.path.join(d, f"{key}.{t}.log")
            if not os.path.exists(lp):
                cells.append("MISSING")
                ok = False
                continue
            lt = open(lp, errors="replace").read()
            e = san_errors(t, lt)
            ex = re.findall(r"^EXIT: (\d+)", lt, re.M)
            sc = sum_count(lt, count_re)
            good = e == 0 and ex and ex[-1] == "0" and re.search(pass_re, lt) and sc is not None and sc > 0
            if e is None:
                cell = "NO_SUMMARY"
            else:
                cell = f"{e}" + ("" if good else f"!(exit={ex[-1] if ex else '?'},pass={'y' if re.search(pass_re, lt) else 'n'},n={sc})")
            api = len(re.findall(r"Program hit cuda\w+", lt))
            if api:
                cell += f" api={api}"
            cells.append(cell)
            ok &= bool(good)
            nsan += 1
        ok_all &= ok
        lines.append(f"{key} | {cu} | {cs[:16]} | {bs[:16]} | {'PASS' if kat_ok else 'FAIL'} ({kc}) | " +
                     " | ".join(cells) + f" | {'PASS' if ok else 'FAIL'}")
    ran = [l for l in lines[1:] if not l.endswith("NOT_RUN")]
    lines.append(f"TV_SAN_SWEEP {'PASS' if ok_all and nsan else 'FAIL'} harnesses={len(ran)} not_run={nrow - len(ran)} "
                 f"tool_runs={nsan}")
    open(os.path.join(d, "SUMMARY_SAN.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ok_all and nsan else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("derive")
    p.add_argument("--cu", required=True)
    p.add_argument("--sass", required=True)
    p.add_argument("--elf")
    p.add_argument("--public", default="")
    p.add_argument("--sigs", required=True)
    p.add_argument("--plan", required=True)
    p = sub.add_parser("parse-check")
    p.add_argument("cu", nargs="+")
    p = sub.add_parser("result")
    for x in ("cu", "form", "obj", "plan", "taint", "res", "sass", "out"):
        p.add_argument("--" + x, required=True)
    p = sub.add_parser("sum-taint")
    p.add_argument("--work", required=True)
    p.add_argument("--forms", required=True)
    p.add_argument("files", nargs="+")
    p = sub.add_parser("sum-san")
    p.add_argument("--work", required=True)
    p.add_argument("--tools", required=True)
    p.add_argument("--spec", action="append", default=[])
    a = ap.parse_args()
    return {"derive": cmd_derive, "parse-check": cmd_parse_check, "result": cmd_result,
            "sum-taint": cmd_sum_taint, "sum-san": cmd_sum_san}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
PYEOF
}

kernel_files() { # kernel_files <tree>: every cuda/tv/*.cu but the harness files
  local f b
  for f in "$1"/cuda/tv/*.cu; do
    b=$(basename "$f")
    case "$b" in *_harness.cu) continue;; esac
    [ -n "$ONLY" ] && ! in_list "$b" "$ONLY" && continue
    [ -n "$SKIP" ] && in_list "$b" "$SKIP" && continue
    echo "$b"
  done
}

# ------------------------------------------------------------- local modes
if [ "$MODE" = parse ]; then
  [ -d "$SRC/cuda/tv" ] || { echo "no $SRC/cuda/tv" >&2; exit 2; }
  tmp=$(mktemp -d)
  write_helper "$tmp/helper.py"
  files=()
  for b in $(kernel_files "$SRC"); do files+=("$SRC/cuda/tv/$b"); done
  python3 "$tmp/helper.py" parse-check "${files[@]}"
  rc=$?
  rm -rf "$tmp"
  echo "TV_TAINT_PARSE_CHECK $([ $rc = 0 ] && echo PASS || echo FAIL) files=${#files[@]}"
  exit $rc
fi

# ---------------------------------------------------------------- pod mode
command -v nvidia-smi >/dev/null 2>&1 || { echo "REFUSED: pod mode needs a GPU box (no nvidia-smi)" >&2; exit 2; }
[ "$(uname -s)" = Linux ] || { echo "REFUSED: pod mode runs nvcc; never on the Mac" >&2; exit 2; }
export PATH=/usr/local/cuda/bin:$PATH
NVCC=/usr/local/cuda/bin/nvcc
[ -x "$NVCC" ] || NVCC=$(command -v nvcc)
[ -n "$WORK" ] || WORK=./artifacts/taint_$(date -u +%Y%m%dT%H%M%SZ)
case "$WORK" in
  /|""|/root|/home|/tmp) echo "REFUSED: --work must be a dedicated subdir (got $WORK)" >&2; exit 2;;
esac
case "$WORK" in *..*) echo "REFUSED: no '..' in --work" >&2; exit 2;; esac
[ -d "$SRC/cuda/tv" ] && [ -f "$SRC/scripts/tv/sass_taint.py" ] || { echo "no cuda/tv or sass_taint.py under $SRC" >&2; exit 2; }
mkdir -p "$WORK"/{tree/scripts/tv,taint,sanitizer,build/kat,build/ctl}
END="$WORK/taint_all.END"
rm -f "$END"
T="$WORK/tree"
cp -a "$SRC/cuda" "$T/"
cp -a "$SRC/scripts/tv/sass_taint.py" "$SRC/scripts/tv/sanitize.sh" "$T/scripts/tv/"
H="$WORK/build/helper.py"
write_helper "$H"
cp "$SCRIPT_PATH" "$WORK/build/tv_taint_all_cuda.sh.copy"
mapfile -t FILES < <(kernel_files "$T")
[ ${#FILES[@]} -gt 0 ] || { echo "no kernel files selected" >&2; echo 1 > "$END"; exit 1; }

{
  echo "label: ${LABEL:-none}"
  echo "host: $(hostname)  date_utc: $(date -u +%FT%TZ)"
  echo "src: $SRC (snapshot copied to $T)"
  echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader | head -1)"
  echo "nvcc: $($NVCC --version | tail -1)"
  echo "compute-sanitizer: $(compute-sanitizer --version 2>&1 | tail -1)"
  echo "cuobjdump: $(cuobjdump --version 2>&1 | tail -1)"
  echo "python3: $(python3 --version 2>&1)"
  echo "files: ${FILES[*]}"
  echo "skip: ${SKIP:-none}  only: ${ONLY:-all}  forms: $FORMS  tools: $TOOLS  phase: $PHASE"
  echo "public_ptrs:"; for e in "${PUBLIC_PTRS[@]}"; do echo "  $e"; done
  echo "lib flags:  -O3 -std=c++17 -arch=sm_90 -I<tree>/cuda -cubin"
  echo "prod flags: -O3 -std=c++17 -gencode=arch=compute_90,code=sm_90 -I<tree>/cuda --pre-include=<tree>/cuda/devpool.h -DFASR_E3_PTX=1 --device-c"
} > "$WORK/taint/env.txt"
cp "$WORK/taint/env.txt" "$WORK/sanitizer/env.txt"
( cd "$T" && sha256sum cuda/tv/*.cu cuda/devpool.h scripts/tv/sass_taint.py scripts/tv/sanitize.sh ) > "$WORK/taint/PINS.sha256"
cp "$WORK/taint/PINS.sha256" "$WORK/sanitizer/PINS.sha256"
echo "SNAPSHOT $T files=${#FILES[@]} pins=$(wc -l < "$WORK/taint/PINS.sha256")"

throttle() { # throttle <max jobs>
  while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n 2>/dev/null || sleep 1; done
}

rc_all=0

# ------------------------------------------------------------ taint phase
taint_controls() {
  local d="$WORK/taint/control" c="$WORK/build/ctl"
  mkdir -p "$d"
  cat > "$c/plant.cu" <<'EOF'
#include <stdint.h>
extern "C" __global__ void tv_plant_branch(const uint64_t* s, uint64_t* o) {
  if (s[threadIdx.x] & 1) o[threadIdx.x] = 7;
}
extern "C" __global__ void tv_plant_index(const uint64_t* s, const uint64_t* t, uint64_t* o) {
  o[threadIdx.x] = t[s[threadIdx.x] & 255];
}
extern "C" __global__ void tv_plant_clean(const uint64_t* s, uint64_t* o) {
  uint64_t v = s[threadIdx.x];
  o[threadIdx.x] = ((v & 1) * 7) ^ (v >> 3);
}
EOF
  $NVCC -O3 -std=c++17 -arch=sm_90 -cubin -o "$c/plant.cubin" "$c/plant.cu" > "$d/plant.nvcc.log" 2>&1 || { echo "TAINT_CONTROL FAIL build"; return 1; }
  local st="$T/scripts/tv/sass_taint.py" ok=1
  python3 "$st" --strict --cubin "$c/plant.cubin" --sig 'tv_plant_branch:ptr=0x210' > "$d/plant_branch.log" 2>&1 && ok=0
  python3 "$st" --strict --cubin "$c/plant.cubin" --sig 'tv_plant_index:ptr=0x210' > "$d/plant_index.log" 2>&1 && ok=0
  python3 "$st" --strict --cubin "$c/plant.cubin" --sig 'tv_plant_clean:ptr=0x210' > "$d/plant_clean.log" 2>&1 || ok=0
  grep -qE 'TAINT_FAIL .*failing=.*(branch|guard)' "$d/plant_branch.log" || ok=0
  grep -qE 'TAINT_FAIL .*index=[1-9]' "$d/plant_index.log" || ok=0
  grep -qE '^TAINT_PASS kernels=1 ' "$d/plant_clean.log" || ok=0
  python3 "$st" --self-test > "$d/sass_taint_selftest.log" 2>&1 || ok=0
  grep -q 'SASS_TAINT_SELFTEST PASS' "$d/sass_taint_selftest.log" || ok=0
  {
    echo "plant_branch: $(tail -1 "$d/plant_branch.log")"
    echo "plant_index:  $(tail -1 "$d/plant_index.log")"
    echo "plant_clean:  $(tail -1 "$d/plant_clean.log")"
    echo "selftest:     $(tail -1 "$d/sass_taint_selftest.log")"
    echo "TAINT_CONTROL $([ $ok = 1 ] && echo PASS || echo FAIL)"
  } | tee "$d/CONTROL.txt"
  [ $ok = 1 ]
}

taint_file() { # taint_file <file.cu> <form>
  local f=$1 form=$2 k=${1%.cu}
  local d="$WORK/taint/$form" b="$WORK/build/$form"
  mkdir -p "$d" "$b"
  local obj
  if [ "$form" = lib ]; then
    obj="$b/$k.cubin"
    ( cd "$T/cuda/tv" && $NVCC -O3 -std=c++17 -arch=sm_90 -I"$T/cuda" -cubin -o "$obj" "$f" ) > "$d/$k.nvcc.log" 2>&1
  else
    obj="$b/$k.o"
    ( cd "$T/cuda/tv" && $NVCC -O3 -std=c++17 -gencode=arch=compute_90,code=sm_90 -I"$T/cuda" \
        --pre-include="$T/cuda/devpool.h" -DFASR_E3_PTX=1 --device-c -o "$obj" "$f" ) > "$d/$k.nvcc.log" 2>&1
  fi
  if [ $? != 0 ]; then
    rm -f "$obj"
  else
    cuobjdump -sass "$obj" > "$b/$k.sass" 2>"$d/$k.cuobjdump.err"
    cuobjdump -elf "$obj" > "$b/$k.elf" 2>>"$d/$k.cuobjdump.err"
    cuobjdump --dump-resource-usage "$obj" > "$d/$k.resource.txt" 2>>"$d/$k.cuobjdump.err"
    python3 "$H" derive --cu "$T/cuda/tv/$f" --sass "$b/$k.sass" --elf "$b/$k.elf" \
      --public "$(public_for "$f")" --sigs "$d/$k.sigs" --plan "$d/$k.plan.txt" > "$d/$k.derive.log" 2>&1
    local args=() r
    while IFS= read -r r; do [ -n "$r" ] && args+=(--sig "$r"); done < "$d/$k.sigs"
    {
      echo "# sass_taint.py --strict --show 60 on $form/$k ($(sha256sum "$obj" | cut -c1-64))"
      echo "# rows: ${#args[@]} / 2"
      python3 "$T/scripts/tv/sass_taint.py" --strict --show 60 --sass "$b/$k.sass" "${args[@]}"
      echo "# exit: $?"
    } > "$d/$k.taint.log" 2>&1
  fi
  python3 "$H" result --cu "$T/cuda/tv/$f" --form "$form" --obj "$obj" --plan "$d/$k.plan.txt" \
    --taint "$d/$k.taint.log" --res "$d/$k.resource.txt" --sass "$b/$k.sass" --out "$d/$k.result" > /dev/null 2>&1
  echo "TAINT_DONE $form $f $(python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(r.get('verdict'),r.get('counts','-'),r.get('kernels'),r.get('checked'),r.get('why',''))" "$d/$k.result" 2>/dev/null)"
}

if [ "$PHASE" = all ] || [ "$PHASE" = taint ]; then
  taint_controls || rc_all=1
  IFS=',' read -r -a FORM_LIST <<< "$FORMS"
  for form in "${FORM_LIST[@]}"; do
    for f in "${FILES[@]}"; do
      throttle "$JOBS"
      taint_file "$f" "$form" &
    done
  done
  wait
  python3 "$H" sum-taint --work "$WORK" --forms "$FORMS" "${FILES[@]}" > /dev/null || rc_all=1
  grep -q '^TAINT_CONTROL PASS' "$WORK/taint/control/CONTROL.txt" || rc_all=1
  tail -1 "$WORK/taint/SUMMARY_TAINT.txt"
fi

# ------------------------------------------------------- KAT + sanitizer
spec_field() { # spec_field <spec> <index 1..7>
  echo "$1" | cut -d'|' -f"$2"
}

kat_build() { # kat_build <spec>
  local s=$1 key cu build out
  key=$(spec_field "$s" 1); cu=$(spec_field "$s" 2); build=$(spec_field "$s" 3)
  out="$WORK/build/kat/$key"
  local flags=(-O3 -std=c++17 -arch=sm_90 -lineinfo -I"$T/cuda" -I"$T/cuda/tv")
  case "$build" in
    pair:*) ( cd "$T/cuda/tv" && $NVCC "${flags[@]}" -o "$out" "${build#pair:}" "$cu" );;
    single:*) ( cd "$T/cuda/tv" && $NVCC "${flags[@]}" -o "$out" "${build#single:}" );;
    macro:*) ( cd "$T/cuda/tv" && $NVCC "${flags[@]}" -D"${build#macro:}" -o "$out" "$cu" );;
    *) return 0;;
  esac > "$WORK/sanitizer/$key.build.log" 2>&1 || { rm -f "$out"; echo "KAT_BUILD FAIL $key"; return 1; }
  echo "KAT_BUILD OK $key $(sha256sum "$out" | cut -c1-16)"
}

run_logged() { # run_logged <log> <args string> <cmd...>
  local log=$1 args=$2; shift 2
  [ "$args" = - ] && args=""
  {
    echo "CMD: $* $args"
    echo "BIN_SHA256: $(sha256sum "${@: -1}" 2>/dev/null | cut -c1-64)"
    echo "START: $(date -u +%FT%TZ)"
  } > "$log"
  # shellcheck disable=SC2086
  ( cd "$WORK/build/kat" && timeout "$TMO" "$@" $args ) >> "$log" 2>&1
  local rc=$?
  { echo "EXIT: $rc"; echo "END: $(date -u +%FT%TZ)"; } >> "$log"
  return $rc
}

san_flags() {
  case "$1" in
    memcheck) echo "--tool memcheck --leak-check full --report-api-errors all";;
    racecheck) echo "--tool racecheck --racecheck-report all";;
    initcheck) echo "--tool initcheck";;
    synccheck) echo "--tool synccheck";;
  esac
}

if [ "$PHASE" = all ] || [ "$PHASE" = kat ]; then
  RUN_SPECS=()
  for s in "${SPECS[@]}"; do
    cu=$(spec_field "$s" 2)
    in_list "$cu" "$(IFS=,; echo "${FILES[*]}")" && RUN_SPECS+=("$s")
  done
  ( bash "$T/scripts/tv/sanitize.sh" --control sm_90 --out "$WORK/sanitizer/control" > "$WORK/sanitizer/control.log" 2>&1 )
  tail -1 "$WORK/sanitizer/control.log"
  grep -q '^TV_SANITIZE_CONTROL PASS' "$WORK/sanitizer/control.log" || rc_all=1
  for s in "${RUN_SPECS[@]}"; do throttle "$JOBS"; kat_build "$s" & done
  wait
  for s in "${RUN_SPECS[@]}"; do
    key=$(spec_field "$s" 1)
    [ -x "$WORK/build/kat/$key" ] || continue
    throttle 4
    ( run_logged "$WORK/sanitizer/$key.kat.log" "$(spec_field "$s" 4)" "$WORK/build/kat/$key"
      echo "KAT_DONE $key exit=$? $(grep -E "$(spec_field "$s" 6)" "$WORK/sanitizer/$key.kat.log" | tail -1)" ) &
  done
  wait
  IFS=',' read -r -a TOOL_LIST <<< "$TOOLS"
  for s in "${RUN_SPECS[@]}"; do
    key=$(spec_field "$s" 1)
    [ -x "$WORK/build/kat/$key" ] || continue
    for t in "${TOOL_LIST[@]}"; do
      throttle "$SAN_JOBS"
      # shellcheck disable=SC2046
      ( run_logged "$WORK/sanitizer/$key.$t.log" "$(spec_field "$s" 5)" compute-sanitizer $(san_flags "$t") \
          --error-exitcode 99 --print-limit 200 "$WORK/build/kat/$key"
        echo "SAN_DONE $key $t exit=$? $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' "$WORK/sanitizer/$key.$t.log" | tail -1)" ) &
    done
  done
  wait
  sargs=()
  for s in "${RUN_SPECS[@]}"; do sargs+=(--spec "$s"); done
  python3 "$H" sum-san --work "$WORK" --tools "$TOOLS" "${sargs[@]}" > /dev/null || rc_all=1
  tail -1 "$WORK/sanitizer/SUMMARY_SAN.txt"
fi

echo "TV_TAINT_ALL $([ $rc_all = 0 ] && echo PASS || echo FAIL) work=$WORK files=${#FILES[@]} phase=$PHASE"
echo "$rc_all" > "$END"
exit $rc_all
