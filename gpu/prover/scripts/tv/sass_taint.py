#!/usr/bin/env python3
"""Static SASS taint check for secret-handling kernels (sm_90).

Author: Deepak Buddha (Lane 6). Input: `cuobjdump -sass` text (stdin, --sass
FILE) or a cubin (--cubin FILE, runs `cuobjdump -sass`). For each kernel named
by a --sig row it follows secret data through the registers with a flow
sensitive dataflow over the control-flow graph (fixpoint, so a taint that
arrives on a loop back edge is seen), and counts:

  branch  a branch, call, return or exit whose guard predicate or register
          operand is secret (rule 1 of spec 3.0: 0 branches on secret
          registers), and a sync, barrier or control op (BSSY, BSYNC, BAR,
          WARPSYNC, YIELD, PREEXIT, ARRIVES, SYNCS, ACQBULK, UCGABAR_*, R2B,
          BMOV to a barrier) with a secret guard or operand
  spill   a secret word stored to local memory (STL) (rule 2: 0 LDL/STL of
          secret words; a secret STL is the only way an LDL can return one)
  index   a memory address register that holds a secret value
  guard   a non-branch instruction predicated on a secret predicate
  varlat  a MUFU (variable latency unit) fed a secret value, or a NANOSLEEP
          with a secret guard or operand
  unresolved  a branch target or operand that could not be resolved
  undecoded   an opcode this tool does not know (conservative: all sources
              taint the destination, and the run fails)

Fatal by default: branch, spill, unresolved, undecoded, and a run that checked
no instruction. `--strict` adds index, guard and varlat. Exit 0 and the last
line `TAINT_PASS ...` on success, exit 1 and `TAINT_FAIL ...` otherwise.

Secret sources (a SIG row): `--sig 'NAME:ptr=0x210,0x218;val=0x220'`. `NAME` is
a substring of the kernel name. `ptr` offsets are constant-bank-0 kernel
parameters that point to secret memory: a load through a register derived from
one returns a secret word. `val` offsets are secret scalar parameters. Each
offset covers 8 bytes (a 64-bit parameter). Parameters start at 0x210 on sm_90.

Model limits (sound where it can be, said where it is not):
  * Registers are tracked by name; a `.64` or `.128` operand covers its pair
    or quad. A bare even source register is read as a pair for the addend of
    `IMAD.WIDE` and for each source of `DADD`, `DMUL`, `DFMA`, `DMNMX`,
    `DSETP` and `D2F`; in other 64-bit ops it is checked by its low half.
    A funnel shift (`SHF`, `USHF`, any `.U64`/`.S64` form) writes 1 register.
    On sm_90, `CS2R` without `.32` writes an even 64-bit pair (`Rd`, `Rd+1`);
    `CS2R.32` writes only `Rd`.
  * `R2P PR, Rs, mask` with a literal mask and no modifier writes only the
    predicates the mask names. Any other form keeps the old taint of P0 to
    P6 (weak update) and makes them varying.
  * `VOTE` and the Hopper uniform `VOTEU`: every operand but the last is a
    destination, the last (the vote predicate) is the source.
  * A carry-out predicate (`IADD3`, `LEA`, `IMAD` forms) is a destination, and
    so is the register of a `LOP3` that also writes a predicate.
  * `VIADDMNMX[.U32|.S32] Rd, Ra, Rb, Rc, Psel` (sm_90 min or max of Ra + Rb
    and Rc; Psel PT is min, !PT is max): Rd gets the guard and all 4 sources.
    A register Psel is also written with that union. Ra, Rb, Rc must each be
    a register (optional `-`, `~`, `.reuse` or `|...|`), a constant bank
    word or an integer literal. Any other modifier or shape is undecoded.
  * Other no-destination ops (NOP, MEMBAR, FENCE, CCTL, DEPBAR, ...) write
    nothing. A secret register inside `[...]` is an index, one elsewhere is
    undecoded.
  * Data written to global memory and read back is not followed.
  * Shared and local memory are 1 cell each: any secret STS taints every LDS.
  * Writes under a guard keep the old taint (weak update). A later reader
    under the same guard (same predicate and polarity, the predicate not
    written since, on every path) sees the guarded value instead.
  * Barriers: a fixpoint over the CFG gives, per instruction, the BSSY
    targets each barrier Bn may hold. An unguarded `BSSY Bn, T` sets {T}, a
    guarded one adds T, `BMOV Bd, Bs` copies Bs (adds if guarded), and any
    other op that names Bn (`B2R`, `R2B`, `BMOV R, Bn`, ...) makes Bn unknown.
    `BSYNC Bn` resumes only at the next instruction when Bn holds exactly
    that target on every path; otherwise it may resume at any BSSY target,
    and the CFG and the fixpoint are rebuilt until no BSYNC widens.
  * `BSSY Bn, T` does not branch: a thread reaches T only through the region.
    So there is no BSSY -> T edge when the BSSY and the instruction before T
    are an unguarded `BSSY Bn, T` and `BSYNC Bn` and T is reachable from the
    instruction after the BSSY. Else the BSSY -> T edge stays
    (over-approximation, no code left unchecked).
  * A `RET` may return after any `CALL`. An `@!PT` or `@!UPT` instruction
    never runs: it writes nothing and only falls through.
  * Uniform registers (UR, UP) are one copy per warp, but the dataflow runs
    per thread. A branch on a per-thread predicate is divergent unless the
    predicate is group-uniform (one value in all threads that run the branch
    together) or holds a value that is the same on all paths. Group-uniform:
    UR, UP, RZ, PT, constants, literals, SR_CTAID and SR_NCTAID, and ALU or
    load results from group-uniform operands under a group-uniform guard.
    Not group-uniform: other S2R and CS2R values, lane ops (SHFL, MATCH,
    ELECT, FSWZADD), atomics, generic, local and matrix loads (LD, LDL,
    LDSM), GETLMEMBASE, MMA, B2R, sync ops, an R2P without a literal mask,
    and each per-thread register written after a divergent branch, at every
    point that 2 of its successors reach. Inside a BSSY region, a secret or
    secret-pointer write to UR or UP in one arm of a divergent branch (up to
    T) is seen in each other arm and at T. Divergence outside any BSSY
    region, or after T, is not modelled for uniform registers.
The self-test (`--selftest` or `--self-test`) runs a clean control and planted
failing kernels (secret branch, spill, index, guard, loop-carried taint,
shared-memory flow, secret scalar parameter, unknown opcode, indirect branch,
secret uniform vote, funnel-shift destination, carry-out and dual
destinations, guard correlation, BSYNC matching, CALL/RET, never-run guard,
VIADDMNMX sources, selector, guard and form, BSSY region paths and fallback,
shared, restored and aliased barriers, secret guards and operands on sync
and control ops, NANOSLEEP, never-run branches and exits, divergent uniform
writes, divergent and group-uniform predicates, R2P masks, 64-bit source
pairs) and passing negative controls.
"""
import argparse
import re
import subprocess
import sys
from collections import OrderedDict

INS_RE = re.compile(r"^\s*/\*([0-9a-fA-F]{4,})\*/\s+(.*?)\s*;\s*(?:/\*.*\*/)?\s*$")
FN_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
NVD_FN_RE = re.compile(r"^\s*\.text\.(\S+?):\s*$")
LABEL_RE = re.compile(r"^\s*\.(L_x_\d+):\s*$")
GUARD_RE = re.compile(r"^@(!?)(U?P(?:T|\d+))\s+")
REG_RE = re.compile(r"(?<![A-Za-z0-9_])(UR|UP|R|P)(\d+)((?:\.[A-Za-z0-9_]+)*)")
CONST_RE = re.compile(r"c\[0x([0-9a-fA-F]+)\]\[0x([0-9a-fA-F]+)\]")
PRED_ONLY_RE = re.compile(r"^!?U?P(?:T|\d+)$")
DESC_RE = re.compile(r"desc\[[^\]]*\]")
PR_RE = re.compile(r"(?<![A-Za-z0-9_])PR(?![A-Za-z0-9_])")
TARGET_HEX_RE = re.compile(r"(?<![A-Za-z0-9_])0x([0-9a-fA-F]+)\s*$")
TARGET_LBL_RE = re.compile(r"\(\.(L_x_\d+)\)")

BRANCH = {"BRA", "BRX", "BRXU", "JMP", "JMX", "CALL", "RET", "EXIT", "BREAK", "KILL"}
UNCOND_END = {"BRA", "JMP", "EXIT", "RET", "BRX", "BRXU", "JMX", "KILL"}
DIVERGE = {"BRA", "BRX", "BRXU", "JMP", "JMX", "CALL", "RET"}
SYNC_CTRL = {"BSSY", "BSYNC", "BAR", "WARPSYNC", "YIELD", "PREEXIT", "ARRIVES", "SYNCS", "ACQBULK",
             "UCGABAR_ARV", "UCGABAR_WAIT", "R2B"}
NODEST = {"DEPBAR", "NOP", "BPT", "MEMBAR", "ERRBAR", "FENCE", "CCTL", "CCTLL", "CCTLT", "LDGDEPBAR",
          "CGAERRBAR"}
LOADS = {"LDG", "LD", "LDS", "LDL", "LDC", "LDSM"}
STORES = {"ST", "STG", "STS", "STL", "STSM", "RED", "REDG"}
ATOMS = {"ATOM", "ATOMS", "ATOMG"}
SETP2 = {"ISETP", "FSETP", "DSETP", "HSETP2", "PLOP3", "SHFL", "VOTE", "VOTEU", "MATCH", "FCHK", "VSETP"}
VOTES = {"VOTE", "VOTEU", "ELECT"}
BAR_RE = re.compile(r"^B\d+$")
CARRY_OUT = {"IADD3", "IADD", "LEA", "IADD32I", "IMAD"}
PRED_REG_RE = re.compile(r"^U?P\d+$")
NOPTR = {"ISETP", "FSETP", "DSETP", "HSETP2", "PLOP3", "R2P", "P2R", "FSET", "VSETP", "FCHK"}
KNOWN_ALU = {
    "IADD3", "IADD", "LOP3", "LOP", "LOP32I", "SHF", "SHL", "SHR", "ISETP", "SEL", "PRMT", "LEA", "MOV", "IABS",
    "IMNMX", "PLOP3", "P2R", "R2P", "FLO", "POPC", "BMSK", "VIADD", "SGXT", "ICMP", "IADD32I", "BREV", "VIMNMX",
    "FSEL", "IMAD", "IMUL", "IMAD32I", "HFMA2", "HADD2", "HMUL2", "HSETP2", "HMNMX2", "FFMA", "FADD", "FMUL",
    "FSETP", "FSET", "FMNMX", "MUFU", "F2F", "F2I", "I2F", "I2I", "I2IP", "F2FP", "FRND", "DADD", "DMUL", "DFMA",
    "DSETP", "D2F", "F2D", "I2FP", "SHFL", "VOTE", "VOTEU", "MATCH", "REDUX", "S2R", "CS2R", "S2UR", "R2UR", "UP2UR",
    "UR2UP", "ULDC", "LDC", "MOVM", "FCHK", "VIABSDIFF", "IDP", "IMMA", "HMMA", "DMMA", "BMMA", "QMMA", "HGMMA",
    "B2R", "R2B", "BMOV", "MOV32I", "IMAD.WIDE", "FADD32I", "FMUL32I", "FFMA32I", "FSWZADD", "SGXT", "LEPC",
    "GETLMEMBASE", "SETLMEMBASE", "VIADDMNMX", "ELECT",
}
DST_RE = re.compile(r"^U?R(?:Z|\d+)$")
_RS = r"U?R(?:Z|\d+)(?:\.reuse)?"
_CB = r"c\[0x[0-9a-fA-F]+\]\[0x[0-9a-fA-F]+\]"
INT_SRC_RE = re.compile(rf"^(?:[-~]?(?:{_RS}|{_CB})|-?\|(?:{_RS}|{_CB})\||-?(?:0x[0-9a-fA-F]+|\d+))$")
VIADDMNMX_MODS = {"U32", "S32"}
REG_ONLY_RE = re.compile(r"^(?:UR|UP|R|P)\d+$")
CONST_FULL_RE = re.compile(r"^c\[0x([0-9a-fA-F]+)\]\[0x([0-9a-fA-F]+)\]$")
LIT_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")
VARY_OPS = {"SHFL", "MATCH", "ELECT", "ATOM", "ATOMS", "ATOMG", "RED", "REDG", "LD", "LDL", "LDSM", "HMMA", "IMMA",
            "DMMA", "BMMA", "QMMA", "HGMMA", "MOVM", "B2R", "NANOSLEEP", "GETLMEMBASE", "FSWZADD"} | SYNC_CTRL
PAIR_RE = re.compile(r"^[-~]?\|?(U?R)(\d+)(?:\.reuse)?\|?$")
D_PAIR = {"DADD", "DMUL", "DFMA", "DMNMX", "DSETP", "D2F"}
UNI_SR_RE = re.compile(r"^SR(?:Z|_CTAID\.[XYZ]|_NCTAID\.[XYZ])$")
KNOWN_MEM = LOADS | STORES | ATOMS | {"LDGSTS"}
MMA = {"HMMA", "IMMA", "DMMA", "BMMA", "QMMA", "HGMMA"}
FATAL_DEFAULT = ("branch", "spill")
FATAL_STRICT = ("branch", "spill", "index", "guard", "varlat")
CLASSES = ("branch", "spill", "index", "guard", "varlat", "unresolved", "undecoded")
UNIFORM_EXTRA = {"UP2UR", "UR2UP", "ULDC", "UCGABAR_ARV", "UCGABAR_WAIT"}


class Ins:
    __slots__ = ("addr", "text", "guard", "gkey", "root", "mods", "ops")

    def __init__(self, addr, text, guard, gkey, root, mods, ops):
        self.addr, self.text, self.guard, self.gkey = addr, text, guard, gkey
        self.root, self.mods, self.ops = root, mods, ops


def split_ops(s):
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    last = "".join(cur).strip()
    if last:
        out.append(last)
    return out


def parse_ins(addr, body):
    guard = gkey = None
    m = GUARD_RE.match(body)
    if m:
        body = body[m.end():]
        if m.group(2) not in ("PT", "UPT"):
            guard = m.group(2)
            gkey = m.group(1) + m.group(2)
        elif m.group(1):
            gkey = "never"
    parts = body.split(None, 1)
    full = parts[0]
    ops = split_ops(parts[1]) if len(parts) > 1 else []
    bits = full.split(".")
    return Ins(addr, body, guard, gkey, bits[0], bits[1:], ops)


def parse_sass(text):
    """-> OrderedDict kernel name -> (list of Ins, label map name -> addr)."""
    kern, cur, labels, pending = OrderedDict(), None, {}, []
    for line in text.splitlines():
        m = FN_RE.match(line) or NVD_FN_RE.match(line)
        if m:
            cur = m.group(1)
            kern[cur] = ([], {})
            pending = []
            continue
        if cur is None:
            continue
        m = LABEL_RE.match(line)
        if m:
            pending.append(m.group(1))
            continue
        m = INS_RE.match(line)
        if m:
            addr = int(m.group(1), 16)
            kern[cur][0].append(parse_ins(addr, m.group(2)))
            for name in pending:
                kern[cur][1][name] = addr
            pending = []
    return kern


def width_of(tokmods):
    if ".128" in tokmods:
        return 4
    if ".64" in tokmods:
        return 2
    return 1


def regs_in(op):
    """Register keys read or named in an operand text (pairs and quads expanded)."""
    out = []
    for m in REG_RE.finditer(op):
        kind, n = m.group(1), int(m.group(2))
        w = width_of(m.group(3)) if kind in ("R", "UR") else 1
        out.extend(f"{kind}{n + k}" for k in range(w))
    if PR_RE.search(op):
        out.extend(f"P{k}" for k in range(7))
    return out


def pair_hi(op):
    """-> [high half] for a bare even register that a 64-bit source reads."""
    m = PAIR_RE.match(op)
    return [f"{m.group(1)}{int(m.group(2)) + 1}"] if m and int(m.group(2)) % 2 == 0 else []


def lit_val(s):
    return int(s, 16) if s.lstrip("-").lower().startswith("0x") else int(s)


def r2p_preds(ins):
    """-> predicates an R2P writes for certain (literal mask, no modifier),
    or None (the write is weak)."""
    ops = ins.ops
    if len(ops) >= 3 and not ins.mods and LIT_RE.match(ops[2]):
        return [f"P{k}" for k in range(7) if (lit_val(ops[2]) >> k) & 1]
    return None


def consts_in(op):
    return [int(m.group(2), 16) for m in CONST_RE.finditer(op) if int(m.group(1), 16) == 0]


def norm_root(root):
    if root in UNIFORM_EXTRA:
        return root
    if root.startswith("U") and root[1:] in KNOWN_ALU:
        return root[1:]
    return root


def dest_width(root, mods):
    if root in MMA:
        return 4
    if root == "SHF":
        return 1
    if root == "CS2R":
        return 2 if not mods or set(mods) <= {"64"} else 1
    if root in ("DADD", "DMUL", "DFMA"):
        return 2
    if any(m in ("WIDE", "64", "F64", "S64", "U64") for m in mods):
        return 4 if "128" in mods else 2
    if "128" in mods:
        return 4
    return 1


class Sig:
    def __init__(self, name, ptr, val):
        self.name, self.ptr, self.val = name, set(ptr), set(val)

    @staticmethod
    def parse(s):
        name, _, rest = s.partition(":")
        ptr, val = [], []
        for part in filter(None, rest.split(";")):
            k, _, v = part.partition("=")
            offs = [int(x, 0) for x in v.split(",") if x.strip()]
            offs = [o + d for o in offs for d in (0, 4)]
            if k.strip() == "ptr":
                ptr += offs
            elif k.strip() == "val":
                val += offs
            else:
                raise SystemExit(f"bad --sig part {part!r}")
        return Sig(name, ptr, val)


class Result:
    def __init__(self):
        self.counts = {c: 0 for c in CLASSES}
        self.viol = []
        self.insns = 0

    def add(self, cls, ins, why=""):
        self.counts[cls] += 1
        self.viol.append((cls, ins.addr, ins.text, why))


def resolve(ins, by_addr, labels):
    """-> instruction index of a direct branch or BSSY target, or None."""
    if not ins.ops:
        return None
    last = ins.ops[-1]
    m = TARGET_HEX_RE.search(last)
    if m and "[" not in last and not REG_RE.search(last):
        return by_addr.get(int(m.group(1), 16))
    m = TARGET_LBL_RE.search(last)
    if m and m.group(1) in labels:
        return by_addr.get(labels[m.group(1)])
    return None


def build_cfg(insns, labels, res):
    n = len(insns)
    by_addr = {ins.addr: i for i, ins in enumerate(insns)}
    bssy_targets = set()
    targets = {}
    call_next = [i + 1 for i, ins in enumerate(insns) if norm_root(ins.root) == "CALL" and i + 1 < n]
    for i, ins in enumerate(insns):
        root = norm_root(ins.root)
        if root in ("BRA", "JMP", "CALL", "BSSY"):
            t = resolve(ins, by_addr, labels)
            if t is None:
                res.add("unresolved", ins, "branch target")
            else:
                targets[i] = t
                if root == "BSSY":
                    bssy_targets.add(t)
        elif root in ("BRX", "BRXU", "JMX"):
            res.add("unresolved", ins, "indirect branch")
    base, skip = [], {}
    for i, ins in enumerate(insns):
        root = norm_root(ins.root)
        s = set()
        nxt = i + 1 if i + 1 < n else None
        if ins.gkey != "never":
            if root in ("BRA", "JMP", "CALL") and i in targets:
                s.add(targets[i])
            if root == "BSSY" and i in targets:
                skip[i] = targets[i]
            if root == "RET":
                s.update(call_next)
        if not (root in UNCOND_END and ins.gkey is None) and nxt is not None:
            s.add(nxt)
        base.append(s)
    bsyncs = [j for j, ins in enumerate(insns) if norm_root(ins.root) == "BSYNC" and ins.gkey != "never"]
    wide = set()
    while True:
        succ = [set(s) for s in base]
        for j in wide:
            succ[j] |= bssy_targets
        canon = []
        for i, t in skip.items():
            ins, prev = insns[i], (insns[t - 1] if t > 0 else None)
            if (ins.gkey is None and len(ins.ops) >= 2 and BAR_RE.match(ins.ops[0]) and i + 1 < n
                    and prev is not None and norm_root(prev.root) == "BSYNC" and prev.gkey is None
                    and prev.ops[:1] == ins.ops[:1]):
                canon.append(i)
            else:
                succ[i].add(t)
        # edges are only added from here on, so a target found reachable stays so
        for i in canon:
            if not reaches(succ, i + 1, skip[i]):
                succ[i].add(skip[i])
        bar = bar_flow(insns, succ, targets)
        more = {j for j in bsyncs if j not in wide and bar[j] is not None
                and bar[j].get(insns[j].ops[0] if insns[j].ops else None) != frozenset({j + 1})}
        if not more:
            return [sorted(s) for s in succ]
        wide |= more


def bar_flow(insns, succ, targets):
    """-> per instruction (None if not reached): barrier -> frozenset of the
    BSSY targets it may hold. A barrier missing from the dict may hold any."""
    IN = [None] * len(insns)
    IN[0] = {}
    work = [0]
    while work:
        i = work.pop()
        out = bar_transfer(insns[i], IN[i], targets.get(i))
        for s in succ[i]:
            new = out if IN[s] is None else {b: v | out[b] for b, v in IN[s].items() if b in out}
            if IN[s] is None or new != IN[s]:
                IN[s] = new
                work.append(s)
    return IN


def bar_transfer(ins, state, t):
    root, ops = norm_root(ins.root), ins.ops
    if ins.gkey == "never" or root in ("BSYNC", "BREAK"):
        return state
    if root == "BSSY":
        writes = {ops[0]: None if t is None else frozenset({t})} if ops and BAR_RE.match(ops[0]) else {}
    elif root == "BMOV" and len(ops) >= 2 and BAR_RE.match(ops[0]):
        writes = {ops[0]: state.get(ops[1]) if BAR_RE.match(ops[1]) else None}
    else:
        writes = {op: None for op in ops if BAR_RE.match(op)}
    if not writes:
        return state
    out = dict(state)
    for b, v in writes.items():
        if ins.guard is not None and v is not None:
            v = v | state[b] if b in state else None
        if v is None:
            out.pop(b, None)
        else:
            out[b] = v
    return out


def rw_sets(ins, sig):
    """-> (registers the instruction may write, registers it reads). Sync and
    other no-destination ops may write every register operand outside [...]."""
    if ins.gkey == "never":
        return frozenset(), frozenset()
    root = norm_root(ins.root)
    every = frozenset(r for op in ins.ops for r in regs_in(op))
    if root in BRANCH:
        return frozenset(), every
    if root in SYNC_CTRL or root in NODEST or root in ("NANOSLEEP", "BMOV"):
        return frozenset(r for op in ins.ops if "[" not in op for r in regs_in(op)), every
    w = (set(), set(), set(), set())
    transfer(ins, (frozenset(), frozenset(), frozenset()), {"smem": False, "local": False}, sig, None, w)
    return frozenset(w[2]), frozenset(w[3])


def vn_operand(op, vn):
    """-> value number of a source operand that is the same in every thread
    at every time (constant bank word, literal, zero, invariant register)."""
    neg = op.startswith("!")
    op = op[1:] if neg else op
    m = CONST_FULL_RE.match(op)
    if m:
        v = ("c", int(m.group(1), 16), int(m.group(2), 16), ())
    elif op in ("PT", "UPT", "RZ", "URZ") or LIT_RE.match(op):
        v = ("k", {"UPT": "PT", "URZ": "RZ"}.get(op, op))
    else:
        v = vn.get(op) if REG_ONLY_RE.match(op) else None
    return None if v is None else (("not", v) if neg else v)


def vn_transfer(ins, state, writes):
    if ins.gkey == "never":
        return state
    out = {r: v for r, v in state.items() if r not in writes}
    root, ops = norm_root(ins.root), ins.ops
    if ins.guard is not None or not ops:
        return out
    keep = tuple(m for m in ins.mods if m != "64")
    if root in ("LDC", "ULDC") and len(ops) == 2 and CONST_FULL_RE.match(ops[1]) and REG_ONLY_RE.match(ops[0]):
        m = CONST_FULL_RE.match(ops[1])
        bank, off, base = int(m.group(1), 16), int(m.group(2), 16), REG_RE.match(ops[0])
        for k in range(2 if "64" in ins.mods else 1):
            out[f"{base.group(1)}{int(base.group(2)) + k}"] = ("c", bank, off + 4 * k, keep)
    elif root == "MOV" and len(ops) == 2 and REG_ONLY_RE.match(ops[0]):
        v = vn_operand(ops[1], state)
        if v is not None:
            out[ops[0]] = v
    elif root in ("ISETP", "PLOP3") and len(ops) >= 3:
        srcs = [vn_operand(o, state) for o in ops[2:]]
        if all(v is not None for v in srcs):
            for k in (0, 1):
                if REG_ONLY_RE.match(ops[k]):
                    out[ops[k]] = (root, keep, k, tuple(srcs))
    for z in ("PT", "UPT", "RZ", "URZ"):
        out.pop(z, None)
    return out


def inv_flow(insns, succ, writes):
    """-> per instruction (None if not reached): register -> value number,
    for registers that hold the same value in every thread on every path."""
    IN = [None] * len(insns)
    IN[0] = {}
    work = [0]
    while work:
        i = work.pop()
        out = vn_transfer(insns[i], IN[i], writes[i])
        for s in succ[i]:
            new = out if IN[s] is None else {r: v for r, v in IN[s].items() if out.get(r) == v}
            if IN[s] is None or new != IN[s]:
                IN[s] = new
                work.append(s)
    return IN


def g_transfer(ins, g, rw):
    """Group-uniform set: per-thread registers that hold one value in all
    threads that run this instruction together. UR, UP, RZ and PT always do."""
    per = [r for r in rw[0] if not r.startswith("U")]
    if not per or ins.gkey == "never":
        return g
    root, gp = norm_root(ins.root), ins.guard
    vary = (root in VARY_OPS or (root == "R2P" and r2p_preds(ins) is None)
            or (root in ("S2R", "CS2R") and not (len(ins.ops) > 1 and UNI_SR_RE.match(ins.ops[1])))
            or (gp is not None and not gp.startswith("U") and gp not in g)
            or any(not r.startswith("U") and r not in g for r in rw[1]))
    out = set(g)
    for r in per:
        if vary or (gp is not None and r not in g):
            out.discard(r)
        else:
            out.add(r)
    return frozenset(out)


def g_flow(insns, succ, rw, inj):
    """-> per instruction (None if not reached): the group-uniform set it sees.
    inj[i] are registers made varying at i (threads that split may rejoin)."""
    IN = [None] * len(insns)
    IN[0] = frozenset()
    work = [0]
    while work:
        i = work.pop()
        out = g_transfer(insns[i], IN[i] - inj[i] if i in inj else IN[i], rw[i])
        for s in succ[i]:
            new = out if IN[s] is None else IN[s] & out
            if IN[s] is None or new != IN[s]:
                IN[s] = new
                work.append(s)
    return [g if g is None or i not in inj else g - inj[i] for i, g in enumerate(IN)]


def divergent(insns, succ, rw, inv):
    """-> branches on a per-thread predicate that threads running together
    may see with different values. Threads split by such a branch may run
    together again at any instruction both successors reach: there, every
    per-thread register written after the split is varying. Not divergent:
    a group-uniform predicate, or one that holds an invariant value (inv)."""
    cand = [d for d, ins in enumerate(insns)
            if norm_root(ins.root) in DIVERGE and ins.guard is not None and not ins.guard.startswith("U")
            and len(set(succ[d])) >= 2 and not (inv[d] is not None and ins.guard in inv[d])]
    div, inj = set(), {}
    while True:
        g = g_flow(insns, succ, rw, inj)
        new = [d for d in cand if d not in div and g[d] is not None and insns[d].guard not in g[d]]
        if not new:
            return div
        div.update(new)
        for d in new:
            arms = [closure(succ, [s], None) for s in sorted(set(succ[d]))]
            regs = frozenset(r for a in arms for x in a for r in rw[x][0] if not r.startswith("U"))
            hits = {}
            for a in arms:
                for x in a:
                    hits[x] = hits.get(x, 0) + 1
            for x, c in hits.items():
                if c >= 2:
                    inj[x] = inj[x] | regs if x in inj else regs


def bssy_regions(insns, labels, succ):
    """-> [(T, region)] per BSSY: region is what the next instruction reaches
    before T."""
    n = len(insns)
    by_addr = {ins.addr: i for i, ins in enumerate(insns)}
    out = []
    for i, ins in enumerate(insns):
        if norm_root(ins.root) != "BSSY" or ins.gkey == "never" or i + 1 >= n:
            continue
        t = resolve(ins, by_addr, labels)
        if t is not None:
            out.append((t, frozenset(closure(succ, [i + 1], t))))
    return out


def uniform_scopes(regions, succ, div):
    """-> [(src, dst)]: a secret uniform write in src is seen at every
    instruction of dst. Per BSSY region and per divergent branch in it, src is
    what one successor reaches before the target T, dst is what another
    successor reaches, plus T (uniform registers are one copy per warp)."""
    out = {}
    for t, region in regions:
        for d in sorted(region & div):
            arms = [frozenset(closure(succ, [s], t)) for s in sorted(set(succ[d]))]
            for a, x in enumerate(arms):
                for b, y in enumerate(arms):
                    if a != b and x:
                        out[(x, y | {t})] = None
    return list(out)


def closure(succ, starts, stop):
    seen = {s for s in starts if s != stop}
    work = list(seen)
    while work:
        x = work.pop()
        for y in succ[x]:
            if y != stop and y not in seen:
                seen.add(y)
                work.append(y)
    return seen


def reaches(succ, a, b):
    seen, work = {a}, [a]
    while work:
        x = work.pop()
        if x == b:
            return True
        for y in succ[x]:
            if y not in seen:
                seen.add(y)
                work.append(y)
    return False


def transfer(ins, state, flags, sig, viol, wrote=None):
    """-> out state (T, P, C). `viol` is a Result to record violations, or None.
    C holds (reg, guard, t, p) for the last write of reg under a guard whose
    predicate has not been written since. `wrote` is None or 3 sets that get
    the registers written secret, written as secret pointers, and written (a
    4th set, if given, gets the registers read)."""
    if ins.gkey == "never":
        return state
    T, P = set(state[0]), set(state[1])
    C = {e[0]: e for e in state[2]}
    root = norm_root(ins.root)
    ops = ins.ops
    gk = ins.gkey
    corr = {r: (e[2], e[3]) for r, e in C.items() if e[1] == gk} if gk else {}
    guard_t = ins.guard is not None and ins.guard in T
    weak = ins.guard is not None

    def tin(r):
        return corr[r][0] if r in corr else r in T

    def pin(r):
        return corr[r][1] if r in corr else r in P

    def out():
        return (frozenset(T), frozenset(P), frozenset(C.values()))

    def src(oplist):
        t = p = False
        for op in oplist:
            for r in regs_in(op):
                t |= tin(r)
                p |= pin(r)
                if wrote is not None and len(wrote) > 3:
                    wrote[3].add(r)
            for off in consts_in(op):
                t |= off in sig.val
                p |= off in sig.ptr
        return t, p

    def assign(dsts, t, p, keep=False):
        dsts = [r for r in dsts if r not in ("RZ", "URZ")]
        if wrote is not None:
            if t:
                wrote[0].update(dsts)
            if p:
                wrote[1].update(dsts)
            wrote[2].update(dsts)
        for r in dsts:
            if t:
                T.add(r)
            elif not (weak or keep):
                T.discard(r)
            if p:
                P.add(r)
            elif not (weak or keep):
                P.discard(r)
            C.pop(r, None)
        preds = {r for r in dsts if PRED_REG_RE.match(r)}
        if preds:
            for r in [r for r, e in C.items() if e[1].lstrip("!") in preds]:
                del C[r]
        if gk and gk.lstrip("!") not in preds:
            for r in dsts:
                C[r] = (r, gk, bool(t), bool(p))

    def dest_regs(opstr, w):
        regs = regs_in(opstr)
        m = REG_RE.search(opstr)
        if m and m.group(1) in ("R", "UR"):
            base = int(m.group(2))
            regs = [f"{m.group(1)}{base + k}" for k in range(max(w, width_of(m.group(3))))]
        return regs

    def rec(cls, why=""):
        if viol is not None:
            viol.add(cls, ins, why)

    if root in BRANCH:
        regs = [r for op in ops for r in regs_in(op)] if root not in ("RET",) else []
        if guard_t or any(tin(r) for r in regs):
            rec("branch", "secret guard or operand")
        return out()
    if guard_t:
        rec("guard", "secret predicate")
    if root in SYNC_CTRL or (root == "BMOV" and ops and BAR_RE.match(ops[0])):
        if guard_t or src([DESC_RE.sub("", op) for op in ops])[0]:
            rec("branch", "secret guard or operand on a sync, barrier or control op")
        return out()
    if root == "NANOSLEEP":
        if guard_t or src(ops)[0]:
            rec("varlat", "secret sleep time or guard")
        return out()
    if root in NODEST:
        for op in ops:
            if src([DESC_RE.sub("", op)])[0]:
                rec("index" if "[" in op else "undecoded", f"secret operand on {ins.root}")
        return out()

    if root == "LDGSTS":
        sr = DESC_RE.sub("", ops[1]) if len(ops) > 1 else ""
        t, p = src([sr])
        if t or p or guard_t:
            flags["smem"] = True
        if any(tin(r) for r in regs_in(sr)):
            rec("index", "secret address")
        return out()

    if root in STORES or root in LOADS or root in ATOMS:
        ai = next((k for k, op in enumerate(ops) if "[" in op and not op.startswith("c[")), None)
        if root == "LDC":
            ai = next((k for k, op in enumerate(ops) if op.startswith("c[")), None)
        if ai is None:
            rec("unresolved", "no address operand")
            ai = len(ops)
        addr_ops = [DESC_RE.sub("", op) for op in ops[ai:ai + 1]]
        before, after = ops[:ai], ops[ai + 1:]
        a_t, a_p = src(addr_ops)
        if root == "LDC":
            # a constant-bank read: secret only through the parameter offsets
            for d in before:
                assign(dest_regs(d, dest_width(root, ins.mods)), a_t or guard_t, a_p)
            return out()
        a_regs = [r for op in addr_ops for r in regs_in(op)]
        if any(tin(r) for r in a_regs):
            rec("index", "secret address register")
        if root in STORES:
            d_t, _ = src(after if root != "ST" else ops[ai + 1:])
            if root == "STL" and (d_t or guard_t):
                rec("spill", "secret word stored to local memory")
            if root in ("STL",) and d_t:
                flags["local"] = True
            if root in ("STS", "STSM") and (d_t or guard_t):
                flags["smem"] = True
            return out()
        # loads and atomics: dests are the register operands before the address
        t = a_t or guard_t or any(tin(r) for r in a_regs)
        if root in ATOMS:
            d_t, _ = src(after)
            t = t or d_t
            if root == "ATOMS" and (d_t or guard_t):
                flags["smem"] = True
        if a_p:
            t = True
        if root in ("LDS", "LDSM") and flags["smem"]:
            t = True
        if root == "LDL" and flags["local"]:
            t = True
        w = dest_width(root, ins.mods)
        for d in before:
            if PRED_ONLY_RE.match(d):
                assign(regs_in(d), t, False)
            else:
                assign(dest_regs(d, w), t, False)
        return out()

    known = root in KNOWN_ALU or root in UNIFORM_EXTRA
    if not known:
        rec("undecoded", f"opcode {ins.root}")
    w = dest_width(root, ins.mods)
    if root == "CS2R" and w == 2 and ops:
        m = REG_RE.match(ops[0])
        if not m or int(m.group(2)) % 2 != 0:
            w = 1
    if root == "VIADDMNMX":
        if (len(ops) == 5 and len(ins.mods) <= 1 and set(ins.mods) <= VIADDMNMX_MODS and DST_RE.match(ops[0])
                and all(INT_SRC_RE.match(o) for o in ops[1:4]) and PRED_ONLY_RE.match(ops[4])):
            t, p = src(ops[1:])
            t = t or guard_t
            assign(dest_regs(ops[0], w), t, p)
            assign(regs_in(ops[4]), t, False)
            return out()
        rec("undecoded", "VIADDMNMX operand form")
    if not ops:
        return out()
    if root == "R2P":
        t, _ = src(ops[1:])
        t = t or guard_t
        preds = r2p_preds(ins)
        assign([f"P{k}" for k in range(7)] if preds is None else preds, t, False, preds is None)
        return out()
    if root in VOTES:
        dsts = [r for d in ops[:-1] for r in (dest_regs(d, 1) if not PRED_ONLY_RE.match(d) else regs_in(d))]
        t, p = src(ops[-1:])
    elif root in SETP2:
        nd = min(2, len(ops))
        dsts = [r for d in ops[:nd] for r in (dest_regs(d, 1) if not PRED_ONLY_RE.match(d) else regs_in(d))]
        srcs = ops[nd:]
        if root in D_PAIR:
            srcs = srcs + [h for o in srcs for h in pair_hi(o)]
        t, p = src(srcs)
    else:
        dsts = dest_regs(ops[0], w)
        k = 1
        if root == "LOP3" and PRED_ONLY_RE.match(ops[0]) and len(ops) >= 7:
            dsts += dest_regs(ops[1], 1)
            k = 2
        if root in CARRY_OUT:
            while k < len(ops) and PRED_ONLY_RE.match(ops[k]):
                dsts += regs_in(ops[k])
                k += 1
        srcs = ops[k:]
        if root in D_PAIR:
            srcs = srcs + [h for o in srcs for h in pair_hi(o)]
        elif root == "IMAD" and "WIDE" in ins.mods and len(srcs) >= 3:
            srcs = srcs + pair_hi(srcs[2])
        t, p = src(srcs)
    if root == "MUFU" and t:
        rec("varlat", "secret operand on a variable-latency unit")
    t = t or guard_t
    if root in NOPTR:
        p = False
    assign(dsts, t, p)
    return out()


def analyze(insns, labels, sig):
    res = Result()
    res.insns = len(insns)
    if not insns:
        return res
    succ = build_cfg(insns, labels, res)
    flags = {"smem": False, "local": False}
    IN, entry = taint_fix(insns, succ, sig, flags, [])
    regions = bssy_regions(insns, labels, succ)
    inside = sorted(set().union(*(r for _, r in regions))) if regions else []
    if any(IN[w] is not None and uniform_secret(insns[w], entry(w), flags, sig) for w in inside):
        rw = [rw_sets(ins, sig) for ins in insns]
        div = divergent(insns, succ, rw, inv_flow(insns, succ, [w for w, _ in rw]))
        scopes = uniform_scopes(regions, succ, div)
        if scopes:
            IN, entry = taint_fix(insns, succ, sig, flags, scopes, IN)
    for i, ins in enumerate(insns):
        if IN[i] is not None:
            transfer(ins, entry(i), flags, sig, res)
    return res


def uniform_secret(ins, state, flags, sig):
    w = (set(), set(), set())
    transfer(ins, state, dict(flags), sig, None, w)
    return any(r.startswith("U") for r in w[0] | w[1])


def taint_fix(insns, succ, sig, flags, scopes, warm=None):
    """-> (IN, entry): the taint fixpoint, with uniform writes of each scope's
    src seen at its dst; entry(i) is the state instruction i sees. warm is a
    fixpoint with fewer injected writes to start from (taint only grows)."""
    srcs = sorted(set().union(*(s for s, _ in scopes))) if scopes else []
    empty = (frozenset(), frozenset(), frozenset())
    uni = [(frozenset(), frozenset())] * len(scopes)
    IN = warm
    while True:
        before = (dict(flags), list(uni))
        add = {}
        for (_, at), (ut, up) in zip(scopes, uni):
            if ut or up:
                for k in at:
                    a = add.get(k, (frozenset(), frozenset()))
                    add[k] = (a[0] | ut, a[1] | up)

        def entry(i):
            if i not in add:
                return IN[i]
            (t, p, c), (ut, up) = IN[i], add[i]
            return (t | ut, p | up, frozenset(e for e in c if e[0] not in ut and e[0] not in up))

        if warm is None:
            IN = [None] * len(insns)
            IN[0] = empty
            work = [0]
        else:
            IN = list(IN)
            work = [i for i in range(len(insns) - 1, -1, -1) if IN[i] is not None]
        while work:
            i = work.pop()
            out = transfer(insns[i], entry(i), flags, sig, None)
            for s in succ[i]:
                new = out if IN[s] is None else (IN[s][0] | out[0], IN[s][1] | out[1], IN[s][2] & out[2])
                if IN[s] is None or new != IN[s]:
                    IN[s] = new
                    work.append(s)
        sec = {}
        for w in srcs:
            if IN[w] is not None:
                wt, wp = set(), set()
                transfer(insns[w], entry(w), flags, sig, None, (wt, wp, set()))
                sec[w] = ({r for r in wt if r.startswith("U")}, {r for r in wp if r.startswith("U")})
        uni = []
        for src, _ in scopes:
            hit = [sec[w] for w in src if w in sec]
            uni.append((frozenset().union(*(h[0] for h in hit)), frozenset().union(*(h[1] for h in hit))))
        if (flags, uni) == before:
            return IN, entry


def run(kern, sigs, fatal, show):
    total = {c: 0 for c in CLASSES}
    n_k = n_i = 0
    lines = []
    for name, (insns, labels) in kern.items():
        sig = next((s for s in sigs if s.name in name), None)
        if sig is None:
            continue
        r = analyze(insns, labels, sig)
        n_k += 1
        n_i += r.insns
        for c in CLASSES:
            total[c] += r.counts[c]
        short = re.sub(r"^_Z\d+", "", name)[:48]
        lines.append(f"TAINT kernel={short} insns={r.insns} " + " ".join(f"{c}={r.counts[c]}" for c in CLASSES))
        for cls, addr, text, why in r.viol[:show]:
            lines.append(f"  VIOL {cls} /*{addr:04x}*/ {text} [{why}]")
    bad = [c for c in CLASSES if total[c] and (c in fatal or c in ("unresolved", "undecoded"))]
    empty = n_k == 0 or n_i == 0
    summary = f"kernels={n_k} insns={n_i} " + " ".join(f"{c}={total[c]}" for c in CLASSES)
    if empty:
        lines.append("TAINT_FAIL no kernel matched a --sig row or no instruction was checked " + summary)
        return False, lines, total
    lines.append(("TAINT_FAIL " if bad else "TAINT_PASS ") + summary + (f" failing={','.join(bad)}" if bad else ""))
    return not bad, lines, total


# ---- self-test: a clean control and planted failing kernels

def mk(name, items):
    """Build cuobjdump-like text. Items: str body, ('label', n) and bodies with @n targets."""
    addr, labels, body = 0, {}, []
    for it in items:
        if isinstance(it, tuple):
            labels[it[1]] = addr
        else:
            body.append((addr, it))
            addr += 0x10
    out = [f"\tFunction : {name}"]
    for a, b in body:
        for n, la in labels.items():
            b = b.replace(f"@{n}", f"0x{la:x}")
        out.append(f"        /*{a:04x}*/  {b} ;   /* 0x0000000000000000 */")
        out.append("                                                  /* 0x000fe20000000000 */")
    return "\n".join(out) + "\n"


SECRET_LOAD = [
    "MOV R1, c[0x0][0x28]",
    "MOV R2, c[0x0][0x210]",
    "MOV R3, c[0x0][0x214]",
    "MOV R6, c[0x0][0x220]",
    "MOV R7, c[0x0][0x224]",
    "LDG.E.64 R4, [R2.64]",
]
CLEAN = SECRET_LOAD + [
    "IMAD.WIDE.U32 R8, R4, R4, RZ",
    "IADD3 R10, P0, R8, 0x1, RZ",
    "S2R R12, SR_TID.X",
    "MOV R13, RZ",
    ("label", "loop"),
    "IADD3 R13, R13, 0x1, RZ",
    "ISETP.LT.AND P1, PT, R13, 0x10, PT",
    "STG.E.64 [R6.64], R8",
    "@P1 BRA @loop",
    "EXIT",
]
SIG1 = Sig.parse("k:ptr=0x210")


def selftest():
    cases = []
    cases.append(("control_clean", mk("k", CLEAN), SIG1, {}, True))
    cases.append(("secret_branch", mk("k", SECRET_LOAD + [
        "ISETP.NE.AND P2, PT, R4, RZ, PT", "@P2 BRA @end", "IADD3 R9, R9, 0x1, RZ", ("label", "end"), "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("secret_spill", mk("k", SECRET_LOAD + [
        "STL [R1], R4", "LDL R9, [R1]", "EXIT"]), SIG1, {"spill": 1}, False))
    cases.append(("public_spill_ok", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "STL [R1], R12", "LDL R9, [R1]", "EXIT"]), SIG1, {}, True))
    cases.append(("secret_index", mk("k", SECRET_LOAD + [
        "IADD3 R20, R4, 0x4, RZ", "LDG.E R21, [R20.64]", "EXIT"]), SIG1, {"index": 1}, "strict"))
    cases.append(("secret_guard", mk("k", SECRET_LOAD + [
        "ISETP.NE.AND P2, PT, R4, RZ, PT", "@P2 STG.E [R6.64], R4", "EXIT"]), SIG1, {"guard": 1}, "strict"))
    cases.append(("loop_carried_taint", mk("k", [
        "MOV R2, c[0x0][0x210]", "MOV R3, c[0x0][0x214]", "MOV R5, RZ", ("label", "loop"),
        "ISETP.NE.AND P0, PT, R5, RZ, PT", "@P0 BRA @done", "LDG.E R5, [R2.64]", "BRA @loop",
        ("label", "done"), "EXIT"]), SIG1, {"branch": 1}, False))
    cases.append(("shared_memory_flow", mk("k", SECRET_LOAD + [
        "S2R R9, SR_TID.X", "STS [R9], R4", "BAR.SYNC 0x0", "LDS R10, [R9]",
        "ISETP.NE.AND P1, PT, R10, RZ, PT", "@P1 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("shared_memory_public_ok", mk("k", SECRET_LOAD + [
        "S2R R9, SR_TID.X", "STS [R9], R9", "BAR.SYNC 0x0", "LDS R10, [R9]",
        "ISETP.NE.AND P1, PT, R10, RZ, PT", "@P1 BRA @end", "NOP", ("label", "end"), "EXIT"]), SIG1, {}, True))
    cases.append(("desc_form_secret_branch", mk("k", [
        "MOV R2, c[0x0][0x210]", "MOV R3, c[0x0][0x214]", "LDG.E.64 R4, desc[UR4][R2.64]",
        "ISETP.NE.AND P2, PT, R4, RZ, PT", "@P2 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("desc_form_secret_index", mk("k", SECRET_LOAD + [
        "IADD3 R20, R4, 0x4, RZ", "LDG.E R21, desc[UR4][R20.64]", "EXIT"]), SIG1, {"index": 1}, "strict"))
    sigv = Sig.parse("k:ptr=0x210;val=0x218")
    cases.append(("secret_scalar_param", mk("k", [
        "MOV R7, c[0x0][0x218]", "ISETP.NE.AND P0, PT, R7, RZ, PT", "@P0 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        sigv, {"branch": 1}, False))
    cases.append(("public_scalar_param_ok", mk("k", [
        "MOV R7, c[0x0][0x230]", "ISETP.NE.AND P0, PT, R7, RZ, PT", "@P0 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        sigv, {}, True))
    cases.append(("varlat_mufu", mk("k", SECRET_LOAD + ["MUFU.RCP R9, R4", "EXIT"]), SIG1, {"varlat": 1}, "strict"))
    cases.append(("unknown_opcode", mk("k", SECRET_LOAD + ["FOOBAR R9, R4", "EXIT"]), SIG1, {"undecoded": 1}, False))
    cases.append(("indirect_branch", mk("k", SECRET_LOAD + ["BRX R12 -0x40", "EXIT"]), SIG1, {"unresolved": 1}, False))
    cases.append(("overwrite_kills_taint", mk("k", SECRET_LOAD + [
        "MOV R4, RZ", "MOV R5, RZ", "ISETP.NE.AND P2, PT, R4, RZ, PT", "@P2 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        SIG1, {}, True))
    cases.append(("voteu_public_ok", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "ISETP.NE.AND P1, PT, R12, RZ, PT", "VOTEU.ANY UR4, UPT, P1",
        "@P1 BRA @end", "NOP", ("label", "end"), "EXIT"]), SIG1, {}, True))
    cases.append(("voteu_secret_ballot_branch", mk("k", SECRET_LOAD + [
        "ISETP.NE.AND P2, PT, R4, RZ, PT", "VOTEU.ANY UR6, UPT, P2", "MOV R9, UR6",
        "ISETP.NE.AND P3, PT, R9, RZ, PT", "@P3 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("voteu_secret_upred_branch", mk("k", SECRET_LOAD + [
        "ISETP.NE.AND P2, PT, R4, RZ, PT", "VOTEU.ALL UP0, !P2", "@UP0 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("shf_u64_one_dest_ok", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "SHF.L.U64.HI R11, R4, 0x3, R5", "IMAD.WIDE.U32 R20, R12, 0x4, R6",
        "LDG.E R22, [R20.64]", "STG.E [R6.64], R11", "EXIT"]), SIG1, {}, True))
    cases.append(("shf_u64_dest_secret_index", mk("k", SECRET_LOAD + [
        "SHF.R.U64 R11, R4, 0x3, R5", "IMAD.WIDE.U32 R20, R11, 0x4, R6", "LDG.E R22, [R20.64]", "EXIT"]),
        SIG1, {"index": 1}, "strict"))
    cases.append(("imad_carry_out_secret_branch", mk("k", SECRET_LOAD + [
        "IMAD.WIDE.U32 R8, P0, R4, R4, RZ", "@P0 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("lop3_pred_and_reg_dest_secret_branch", mk("k", SECRET_LOAD + [
        "LOP3.LUT P1, R9, R4, 0xff, RZ, 0xc0, !PT", "ISETP.NE.AND P2, PT, R9, RZ, PT", "@P2 BRA @end", "NOP",
        ("label", "end"), "EXIT"]), SIG1, {"branch": 1}, False))
    guarded = ["S2R R12, SR_TID.X", "ISETP.GE.U32.AND P0, PT, R12, 0x10, PT", "MOV R8, R4",
               "@!P0 MOV R8, c[0x0][0x220]", "@!P0 MOV R9, c[0x0][0x224]"]
    cases.append(("guard_correlated_ok", mk("k", SECRET_LOAD + guarded + [
        "@!P0 LDG.E R10, [R8.64]", "EXIT"]), SIG1, {}, True))
    cases.append(("guard_opposite_polarity_index", mk("k", SECRET_LOAD + guarded + [
        "@P0 LDG.E R10, [R8.64]", "EXIT"]), SIG1, {"index": 1}, "strict"))
    cases.append(("guard_pred_rewritten_index", mk("k", SECRET_LOAD + guarded + [
        "ISETP.GE.U32.AND P0, PT, R12, 0x20, PT", "@!P0 LDG.E R10, [R8.64]", "EXIT"]),
        SIG1, {"index": 1}, "strict"))
    cases.append(("guard_join_one_path_index", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "ISETP.GE.U32.AND P0, PT, R12, 0x10, PT", "ISETP.NE.AND P1, PT, R12, 0x3, PT",
        "MOV R8, R4", "@P1 BRA @skip", "@!P0 MOV R8, c[0x0][0x220]", "@!P0 MOV R9, c[0x0][0x224]",
        ("label", "skip"), "@!P0 LDG.E R10, [R8.64]", "EXIT"]), SIG1, {"index": 1}, "strict"))
    bsync = SECRET_LOAD + [
        "S2R R12, SR_TID.X", "ISETP.NE.AND P1, PT, R12, RZ, PT",
        "BSSY B0, @j1", "@P1 BRA @s1", "NOP", ("label", "s1"), "BSYNC B0", ("label", "j1"),
        "BSSY B0, @j2", "@P1 BRA @s2", "IMAD.WIDE.U32 R20, R12, 0x4, R6", "LDG.E R22, [R20.64]",
        "MOV R12, R4", "STG.E [R6.64], R12", ("label", "s2"), "BSYNC B0"]
    cases.append(("bsync_matched_ok", mk("k", bsync + [("label", "j2"), "EXIT"]), SIG1, {}, True))
    cases.append(("bsync_unmatched_all_targets_index", mk("k", bsync + ["NOP", ("label", "j2"), "EXIT"]),
        SIG1, {"index": 1}, "strict"))
    cases.append(("call_ret_flows_back_branch", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "CALL.REL.NOINC @sub", "ISETP.NE.AND P2, PT, R12, RZ, PT", "@P2 BRA @end", "NOP",
        ("label", "end"), "EXIT", ("label", "sub"), "MOV R12, R4", "RET.REL.NODEC R20 0x0"]),
        SIG1, {"branch": 1}, False))
    cases.append(("never_guard_keeps_taint_branch", mk("k", SECRET_LOAD + [
        "MOV R9, R4", "@!PT MOV R9, RZ", "ISETP.NE.AND P2, PT, R9, RZ, PT", "@P2 BRA @end", "NOP",
        ("label", "end"), "EXIT"]), SIG1, {"branch": 1}, False))
    # VIADDMNMX operand forms as ptxas 12.9 emits them for sm_90
    pub3 = ["S2R R12, SR_TID.X", "MOV R13, c[0x0][0x230]", "MOV R14, c[0x0][0x234]"]
    tail = ["ISETP.NE.AND P0, PT, R9, RZ, PT", "@P0 BRA @end", "NOP", ("label", "end"), "EXIT"]
    cases.append(("viaddmnmx_public_bound_and_index_ok", mk("k", SECRET_LOAD + [
        "S2R R2, SR_CTAID.X", "MOV R3, c[0x0][0x230]", "ULDC UR4, c[0x0][0x234]", "IMAD R2, R2, R3, RZ",
        "VIADDMNMX.U32 R3, R2, R3, UR4, PT", "S2R R12, SR_TID.X", "VIADDMNMX R13, R12.reuse, -R2, R3, !PT",
        "VIADDMNMX.U32 R14, R12, 0x7, R13, PT", "ISETP.GE.U32.AND P0, PT, R2, R3, PT", "@P0 BRA @end",
        ("label", "loop"), "IMAD.WIDE.U32 R20, R14, 0x4, R6", "LDG.E R22, [R20.64]", "STG.E [R20.64], R4",
        "VIADD R2, R2, 0x1", "ISETP.LT.U32.AND P0, PT, R2, R3, PT", "@P0 BRA @loop", ("label", "end"), "EXIT"]),
        SIG1, {}, "strict_pass"))
    cases.append(("viaddmnmx_secret_src0_loop_branch", mk("k", SECRET_LOAD + [
        "S2R R2, SR_CTAID.X", "ULDC UR4, c[0x0][0x234]", "VIADDMNMX.U32 R3, R4, R2, UR4, PT",
        "ISETP.GE.U32.AND P0, PT, R2, R3, PT", "@P0 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("viaddmnmx_secret_src1_index", mk("k", SECRET_LOAD + pub3 + [
        "VIADDMNMX R20, R12, -R4, R13, !PT", "LDG.E R21, [R20.64]", "EXIT"]), SIG1, {"index": 1}, "strict"))
    cases.append(("viaddmnmx_secret_uniform_src2_branch", mk("k", SECRET_LOAD + pub3 + [
        "R2UR UR6, R4", "VIADDMNMX.U32 R9, R12, R13, UR6, PT"] + tail), SIG1, {"branch": 1}, False))
    cases.append(("viaddmnmx_secret_selector_branch", mk("k", SECRET_LOAD + pub3 + [
        "ISETP.NE.AND P3, PT, R4, RZ, PT", "VIADDMNMX R9, R12, R13, R14, P3"] + tail), SIG1, {"branch": 1}, False))
    cases.append(("viaddmnmx_secret_guard_dest_branch", mk("k", SECRET_LOAD + pub3 + [
        "ISETP.NE.AND P3, PT, R4, RZ, PT", "@P3 VIADDMNMX R9, R12, R13, R14, PT"] + tail),
        SIG1, {"guard": 1, "branch": 1}, False))
    cases.append(("viaddmnmx_pred_operand_also_written", mk("k", SECRET_LOAD + pub3 + [
        "ISETP.NE.AND P1, PT, R12, RZ, PT", "VIADDMNMX R9, R4, R12, R14, P1", "@P1 BRA @end", "NOP",
        ("label", "end"), "EXIT"]), SIG1, {"branch": 1}, False))
    cases.append(("viaddmnmx_unknown_form_undecoded", mk("k", SECRET_LOAD + pub3 + [
        "VIADDMNMX R9, R12, R13, R14", "EXIT"]), SIG1, {"undecoded": 1}, False))
    # BSSY Bn, T: T is reached through the region, not by a BSSY -> T edge
    loop_head = SECRET_LOAD + ["S2R R12, SR_TID.X", "MOV R13, RZ", ("label", "loop"),
                               "IADD3 R8, P2, R4, R4, RZ", "SEL R9, RZ, 0x1, P2", "IADD3 R8, R8, R9, RZ"]
    loop_tail = ["IADD3 R13, R13, 0x1, RZ", "@!P2 BRA @loop", "EXIT"]
    region = ["BSSY B1, @sync", "ISETP.GE.U32.AND P2, PT, R13, 0xf, PT", "ISETP.NE.AND P1, PT, R12, RZ, PT",
              "@P1 BRA @skip", "STG.E.64 [R6.64], R8", ("label", "skip"), "BSYNC B1"]
    benign = loop_head + region + [("label", "sync")] + loop_tail
    cases.append(("bssy_stale_carry_pred_public_loop_ok", mk("k", benign), SIG1, {}, "strict_pass"))
    cases.append(("bssy_secret_branch_in_region", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "BSSY B0, @sync", "ISETP.NE.AND P3, PT, R4, RZ, PT", "@P3 BRA @skip",
        "IADD3 R9, R12, 0x1, RZ", ("label", "skip"), "BSYNC B0", ("label", "sync"), "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("bssy_region_bypass_keeps_stale_pred_branch", mk("k", loop_head + [
        "BSSY B1, @sync", "ISETP.NE.AND P1, PT, R12, RZ, PT", "@P1 BRA @skip",
        "ISETP.GE.U32.AND P2, PT, R13, 0xf, PT", "STG.E.64 [R6.64], R8", ("label", "skip"), "BSYNC B1",
        ("label", "sync")] + loop_tail), SIG1, {"branch": 1}, False))
    cases.append(("bssy_secret_pred_from_region_branch", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "ISETP.NE.AND P1, PT, R12, RZ, PT", "BSSY B0, @sync", "@P1 BRA @skip",
        "ISETP.NE.AND P2, PT, R4, RZ, PT", ("label", "skip"), "BSYNC B0", ("label", "sync"), "@P2 BRA @end",
        "NOP", ("label", "end"), "EXIT"]), SIG1, {"branch": 1}, False))
    noncanon = loop_head + region + ["NOP", ("label", "sync")] + loop_tail
    cases.append(("bssy_noncanonical_keeps_skip_edge_branch", mk("k", noncanon), SIG1, {"branch": 1}, False))
    cases.append(("bssy_target_unreached_keeps_skip_edge_branch", mk("k", SECRET_LOAD + [
        "IADD3 R8, P2, R4, R4, RZ", "BSSY B0, @sync", "EXIT", "BSYNC B0", ("label", "sync"), "@P2 BRA @end",
        "NOP", ("label", "end"), "EXIT"]), SIG1, {"branch": 1}, False))
    # a BSYNC resumes where its barrier says; if that is not one known T, any T
    tid = ["S2R R12, SR_TID.X", "ISETP.NE.AND P1, PT, R12, RZ, PT"]
    sec = ["ISETP.NE.AND P2, PT, R4, RZ, PT"]
    end = ["@P2 BRA @done", "NOP", ("label", "done"), "EXIT"]
    shared = SECRET_LOAD + tid + [
        "BSSY B0, @t1", "@P1 BRA @shared", "NOP", ("label", "shared"), "BSYNC B0", ("label", "t1")] + sec + [
        "BSSY B0, @t2", "@P1 BRA @shared", "ISETP.GE.AND P2, PT, R12, 0x4, PT", "BSYNC B0", ("label", "t2")] + end
    cases.append(("bsync_shared_by_two_regions_branch", mk("k", shared), SIG1, {"branch": 1}, False))
    cases.append(("bsync_barrier_saved_and_restored_branch", mk("k", SECRET_LOAD + tid + sec + [
        "BSSY B0, @outer", "B2R R10, B0", "@P1 BRA @isync", "ISETP.GE.AND P2, PT, R12, 0x4, PT", "BSSY B0, @inner",
        "NOP", ("label", "isync"), "BSYNC B0", ("label", "inner"), "R2B B0, R10", "BSYNC B0", ("label", "outer")]
        + end), SIG1, {"branch": 1}, False))
    cases.append(("bsync_bmov_alias_branch", mk("k", SECRET_LOAD + tid + [
        "BSSY B1, @t1", "NOP", ("label", "b1sync"), "BSYNC B1", ("label", "t1")] + sec + [
        "BSSY B0, @t2", "BMOV B1, B0", "@P1 BRA @b1sync", "ISETP.GE.AND P2, PT, R12, 0x4, PT", "BSYNC B0",
        ("label", "t2")] + end), SIG1, {"branch": 1}, False))
    cases.append(("bsync_nested_distinct_barriers_ok", mk("k", SECRET_LOAD + tid + [
        "BSSY B0, @o", "BSSY B1, @i", "@P1 BRA @is", "NOP", ("label", "is"), "BSYNC B1", ("label", "i"),
        "IMAD.WIDE.U32 R20, R12, 0x4, R6", "LDG.E R22, [R20.64]", "@P1 BRA @os", "MOV R12, R4",
        "STG.E [R6.64], R12", ("label", "os"), "BSYNC B0", ("label", "o"), "EXIT"]), SIG1, {}, "strict_pass"))
    # sync, barrier and control ops: a secret guard or operand is control flow
    for op in ("BSYNC B0", "BSSY B0, @t", "BAR.SYNC 0x0", "YIELD"):
        body = ["BSSY B0, @t", f"@P2 {op}", "NOP", "BSYNC B0"] if op == "BSYNC B0" else [f"@P2 {op}", "NOP"]
        cases.append((f"secret_guard_{op.split()[0].split('.')[0].lower()}_branch", mk("k", SECRET_LOAD + sec + body
            + ([("label", "t")] if "@t" in " ".join(body) else []) + ["EXIT"]), SIG1, {"branch": 1, "guard": 1}, False))
    cases.append(("warpsync_secret_mask_branch", mk("k", SECRET_LOAD + ["WARPSYNC R4", "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("r2b_secret_barrier_branch", mk("k", SECRET_LOAD + ["R2B B0, R4", "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("bmov_secret_into_barrier_branch", mk("k", SECRET_LOAD + ["BMOV.32 B0, R4", "EXIT"]),
        SIG1, {"branch": 1}, False))
    cases.append(("nanosleep_secret_varlat", mk("k", SECRET_LOAD + ["NANOSLEEP R4", "EXIT"]),
        SIG1, {"varlat": 1}, "strict"))
    cases.append(("nodest_secret_address_index", mk("k", SECRET_LOAD + [
        "IADD3 R20, R4, 0x4, RZ", "CCTL.E.PF2 [R20.64]", "EXIT"]), SIG1, {"index": 1}, "strict"))
    cases.append(("elect_secret_member_branch", mk("k", SECRET_LOAD + sec + [
        "ELECT P0, URZ, P2", "@P0 BRA @done", "NOP", ("label", "done"), "EXIT"]), SIG1, {"branch": 1}, False))
    cases.append(("public_sync_ops_ok", mk("k", SECRET_LOAD + tid + [
        "VOTE.ANY R13, PT, PT", "@P1 BAR.SYNC 0x0", "WARPSYNC 0xffffffff", "WARPSYNC R13", "@P1 YIELD",
        "NANOSLEEP 0x20", "NANOSLEEP R12", "CCTL.E.PF2 [R6.64]", "MEMBAR.SC.GPU", "ELECT P2, URZ, PT",
        "@P2 BRA @done", "NOP", ("label", "done"), "EXIT"]), SIG1, {}, "strict_pass"))
    # @!PT never runs: it only falls through
    cases.append(("never_exit_falls_through_branch", mk("k", SECRET_LOAD + ["@!PT EXIT"] + sec + end),
        SIG1, {"branch": 1}, False))
    cases.append(("never_bra_falls_through_branch", mk("k", SECRET_LOAD + ["@!PT BRA @done"] + sec + end),
        SIG1, {"branch": 1}, False))
    cases.append(("never_bra_target_not_reached_ok", mk("k", SECRET_LOAD + [
        "@!PT BRA @leak", "EXIT", ("label", "leak")] + sec + end), SIG1, {}, True))
    # VIADDMNMX: only register, constant and literal sources with U32 or S32
    cases.append(("viaddmnmx_pred_src_undecoded", mk("k", SECRET_LOAD + [
        "MOV R13, c[0x0][0x230]", "VIADDMNMX R9, P1, R4, R13, PT", "@P1 BRA @done", "NOP", ("label", "done"),
        "EXIT"]), SIG1, {"undecoded": 1}, False))
    cases.append(("viaddmnmx_mem_src_undecoded", mk("k", SECRET_LOAD + [
        "MOV R13, c[0x0][0x230]", "VIADDMNMX R9, R4, [R12], R13, PT", "EXIT"]), SIG1, {"undecoded": 1}, False))
    cases.append(("viaddmnmx_x_mod_undecoded", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "VIADDMNMX.U32.X R9, R12, R12, R12, PT", "EXIT"]), SIG1, {"undecoded": 1}, False))
    cases.append(("viaddmnmx_secret_abs_src_branch", mk("k", SECRET_LOAD + pub3 + [
        "VIADDMNMX R9, R12, |R4|, R13, PT"] + tail), SIG1, {"branch": 1}, False))
    cases.append(("viaddmnmx_secret_param_src_branch", mk("k", SECRET_LOAD + pub3 + [
        "VIADDMNMX R9, R12, c[0x0][0x218], R13, PT"] + tail), sigv, {"branch": 1}, False))
    cases.append(("viaddmnmx_secret_neg_selector_branch", mk("k", SECRET_LOAD + pub3 + [
        "ISETP.NE.AND P3, PT, R4, RZ, PT", "VIADDMNMX R9, R12, R13, R14, !P3"] + tail), SIG1, {"branch": 1}, False))
    cases.append(("viaddmnmx_s32_secret_branch", mk("k", SECRET_LOAD + pub3 + [
        "VIADDMNMX.S32 R9, R4, R12, R13, PT"] + tail), SIG1, {"branch": 1}, False))
    cases.append(("viaddmnmx_public_forms_ok", mk("k", SECRET_LOAD + pub3 + [
        "ISETP.NE.AND P3, PT, R12, RZ, PT", "VIADDMNMX.S32 R9, R12, |R13|, R14, PT",
        "VIADDMNMX R10, R12, c[0x0][0x230], R13, !P3", "VIADDMNMX R11, -R12, ~R13, 0x10, PT",
        "IMAD.WIDE.U32 R20, R10, 0x4, R6", "LDG.E R22, [R20.64]", "IADD3 R9, R9, R11, RZ"] + tail),
        sigv, {}, "strict_pass"))
    # uniform registers are warp-wide: a write in one arm of a region is seen in all
    cases.append(("uniform_divergent_r2ur_branch", mk("k", SECRET_LOAD + tid + [
        "BSSY B0, @t", "@P1 BRA @else", "R2UR UR6, R4", "BRA @join", ("label", "else"),
        "ISETP.NE.AND P3, PT, RZ, UR6, PT", "@P3 BRA @join", "NOP", ("label", "join"), "BSYNC B0", ("label", "t"),
        "EXIT"]), SIG1, {"branch": 1}, False))
    cases.append(("uniform_exit_arm_clobber_branch", mk("k", SECRET_LOAD + tid + [
        "BSSY B0, @t", "@P1 BRA @else", "S2UR UR6, SR_CTAID.X", "BRA @join", ("label", "else"), "R2UR UR6, R4",
        "EXIT", ("label", "join"), "BSYNC B0", ("label", "t"), "ISETP.NE.AND P3, PT, RZ, UR6, PT", "@P3 BRA @done",
        "NOP", ("label", "done"), "EXIT"]), SIG1, {"branch": 1}, False))
    cases.append(("uniform_sequential_reuse_ok", mk("k", SECRET_LOAD + [
        "BSSY B0, @t", "S2UR UR6, SR_CTAID.X", "UISETP.NE.AND UP0, UPT, UR6, URZ, UPT", "@UP0 BRA @s",
        "R2UR UR6, R4", "MOV R9, UR6", "STG.E [R6.64], R9", "S2UR UR6, SR_CTAID.X", ("label", "s"), "BSYNC B0",
        ("label", "t"), "ISETP.NE.AND P3, PT, RZ, UR6, PT", "@P3 BRA @done", "NOP", ("label", "done"), "EXIT"]),
        SIG1, {}, "strict_pass"))
    cases.append(("uniform_public_write_in_arm_ok", mk("k", SECRET_LOAD + tid + [
        "MOV R9, R4", "STG.E [R6.64], R9", "BSSY B0, @t", "@P1 BRA @else", "S2UR UR6, SR_CTAID.X", "BRA @join",
        ("label", "else"), "R2UR UR6, R12", "ISETP.NE.AND P3, PT, RZ, UR6, PT", "@P3 BRA @join", "NOP",
        ("label", "join"), "BSYNC B0", ("label", "t"), "ISETP.NE.AND P3, PT, RZ, UR6, PT", "@P3 BRA @done", "NOP",
        ("label", "done"), "EXIT"]), SIG1, {}, "strict_pass"))
    # a predicate is divergent if threads split earlier set it apart
    arm2 = ["BSSY B1, @t2", "@P0 BRA @else", "R2UR UR6, R4", "BRA @join", ("label", "else"),
            "ISETP.NE.AND P3, PT, RZ, UR6, PT", "@P3 BRA @join", "NOP", ("label", "join"), "BSYNC B1",
            ("label", "t2"), "EXIT"]
    cases.append(("uniform_merged_pred_divergent_branch", mk("k", SECRET_LOAD + tid + [
        "BSSY B0, @t1", "@P1 BRA @arm", "PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0", "BRA @mrg", ("label", "arm"),
        "PLOP3.LUT P0, PT, PT, PT, PT, 0x8, 0x0", ("label", "mrg"), "BSYNC B0", ("label", "t1")] + arm2),
        SIG1, {"branch": 1}, False))
    cases.append(("uniform_merged_invariant_pred_ok", mk("k", SECRET_LOAD + tid + [
        "BSSY B0, @t1", "@P1 BRA @arm", "PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0", "BRA @mrg", ("label", "arm"),
        "PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0", ("label", "mrg"), "BSYNC B0", ("label", "t1")] + arm2),
        SIG1, {}, "strict_pass"))
    cases.append(("uniform_guarded_write_pred_branch", mk("k", SECRET_LOAD + tid + [
        "MOV R20, RZ", "@P1 MOV R20, 0x1", "ISETP.NE.AND P0, PT, R20, RZ, PT"] + arm2), SIG1, {"branch": 1}, False))
    cases.append(("uniform_elect_pred_branch", mk("k", SECRET_LOAD + ["ELECT P0, URZ, PT"] + arm2),
                  SIG1, {"branch": 1}, False))
    cases.append(("uniform_ctaid_pred_ok", mk("k", SECRET_LOAD + [
        "S2R R20, SR_CTAID.X", "ISETP.NE.AND P0, PT, R20, RZ, PT"] + arm2), SIG1, {}, "strict_pass"))
    cases.append(("uniform_copy_pred_ok", mk("k", SECRET_LOAD + [
        "PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0"] + arm2), SIG1, {}, "strict_pass"))
    cases.append(("uniform_loop_exit_ok", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "BSSY B0, @t", ("label", "loop"), "R2UR UR6, R4", "UIADD3 UR7, UR6, 0x1, URZ",
        "MOV R9, UR7", "STG.E [R6.64], R9", "S2UR UR6, SR_CTAID.X", "ISETP.NE.AND P3, PT, RZ, UR6, PT",
        "@P3 BRA @skip", "NOP", ("label", "skip"), "IADD3 R12, R12, 0x20, RZ",
        "ISETP.LT.U32.AND P0, PT, R12, 0x100, PT", "@P0 BRA @loop", "BSYNC B0", ("label", "t"), "EXIT"]),
        SIG1, {}, "strict_pass"))
    # R2P writes only the predicates of a literal mask; other forms are weak
    p0end = ["@P0 BRA @end", "NOP", ("label", "end"), "EXIT"]
    cases.append(("r2p_partial_mask_keeps_secret_branch", mk("k", SECRET_LOAD + [
        "ISETP.NE.AND P0, PT, R4, RZ, PT", "S2R R12, SR_TID.X", "R2P PR, R12, 0x2"] + p0end),
        SIG1, {"branch": 1}, False))
    cases.append(("r2p_partial_mask_keeps_divergence_branch", mk("k", SECRET_LOAD + [
        "S2R R12, SR_TID.X", "ISETP.NE.AND P0, PT, R12, RZ, PT", "R2P PR, RZ, 0x2"] + arm2),
        SIG1, {"branch": 1}, False))
    cases.append(("r2p_register_mask_weak_branch", mk("k", SECRET_LOAD + [
        "ISETP.NE.AND P0, PT, R4, RZ, PT", "S2R R12, SR_TID.X", "R2P PR, R12, R13"] + p0end),
        SIG1, {"branch": 1}, False))
    cases.append(("r2p_register_mask_varying_branch", mk("k", SECRET_LOAD + [
        "ISETP.NE.AND P0, PT, RZ, RZ, PT", "MOV R13, 0x7f", "R2P PR, RZ, R13"] + arm2), SIG1, {"branch": 1}, False))
    cases.append(("r2p_full_mask_overwrite_ok", mk("k", SECRET_LOAD + [
        "ISETP.NE.AND P0, PT, R4, RZ, PT", "R2P PR, RZ, 0x7f"] + p0end), SIG1, {}, "strict_pass"))
    cases.append(("uniform_getlmembase_pred_branch", mk("k", SECRET_LOAD + [
        "GETLMEMBASE R20", "ISETP.NE.AND P0, PT, R20, RZ, PT"] + arm2), SIG1, {"branch": 1}, False))
    cases.append(("uniform_fswzadd_pred_branch", mk("k", SECRET_LOAD + [
        "FSWZADD R20, RZ, RZ, 0x99", "FSETP.NE.AND P0, PT, R20, RZ, PT"] + arm2), SIG1, {"branch": 1}, False))
    cases.append(("uniform_ld_pred_branch", mk("k", SECRET_LOAD + [
        "LD.E R20, [R6.64]", "ISETP.NE.AND P0, PT, R20, RZ, PT"] + arm2), SIG1, {"branch": 1}, False))
    # 64-bit sources read both halves of a bare even register
    cases.append(("imad_wide_secret_addend_high_branch", mk("k", SECRET_LOAD + [
        "MOV R12, RZ", "MOV R13, R4", "IMAD.WIDE.U32 R20, R10, 0x4, R12", "ISETP.NE.AND P0, PT, R21, RZ, PT"] + p0end),
        SIG1, {"branch": 1}, False))
    cases.append(("imad_wide_addend_pair_ok", mk("k", SECRET_LOAD + [
        "MOV R12, RZ", "MOV R13, RZ", "MOV R14, R4", "IMAD.WIDE.U32 R20, R10, 0x4, R12",
        "ISETP.NE.AND P0, PT, R21, RZ, PT"] + p0end), SIG1, {}, "strict_pass"))
    cases.append(("dsetp_secret_high_half_branch", mk("k", SECRET_LOAD + [
        "MOV R16, RZ", "MOV R17, R4", "DSETP.GT.AND P0, PT, R16, RZ, PT"] + p0end), SIG1, {"branch": 1}, False))
    cases.append(("dadd_secret_high_half_branch", mk("k", SECRET_LOAD + [
        "MOV R16, RZ", "MOV R17, R4", "DADD R18, RZ, -|R16|", "ISETP.NE.AND P0, PT, R18, RZ, PT"] + p0end),
        SIG1, {"branch": 1}, False))
    cases.append(("dfma_public_pairs_ok", mk("k", SECRET_LOAD + [
        "MOV R16, RZ", "MOV R17, RZ", "MOV R15, R4", "DFMA R20, R16, R16.reuse, RZ",
        "ISETP.NE.AND P0, PT, R20, RZ, PT"] + p0end), SIG1, {}, "strict_pass"))
    cases.append(("viaddmnmx_two_mods_undecoded", mk("k", SECRET_LOAD + pub3 + [
        "VIADDMNMX.U32.U32 R9, R12, R13, R14, PT", "EXIT"]), SIG1, {"undecoded": 1}, False))
    cases.append(("viaddmnmx_lone_x_mod_undecoded", mk("k", SECRET_LOAD + pub3 + [
        "VIADDMNMX.X R9, R12, R13, R14, PT", "EXIT"]), SIG1, {"undecoded": 1}, False))
    # CS2R without .32 writes an even 64-bit pair; CS2R.32 writes only Rd
    cases.append(("cs2r_64_clears_pair_ok", mk("k", SECRET_LOAD + [
        "MOV R72, R4", "MOV R73, R4", "CS2R R72, SRZ", "VIADD R73, R73, 0x1",
        "ISETP.GE.U32.AND P0, PT, R73, 0x10, PT", "@!P0 BRA @end", "NOP", ("label", "end"), "EXIT"]),
        SIG1, {}, "strict_pass"))
    cases.append(("cs2r_32_keeps_hi_taint_branch", mk("k", SECRET_LOAD + [
        "MOV R72, R4", "MOV R73, R4", "CS2R.32 R72, SRZ", "ISETP.NE.AND P0, PT, R73, RZ, PT"] + p0end),
        SIG1, {"branch": 1}, False))
    cases.append(("cs2r_32_clears_lo_ok", mk("k", SECRET_LOAD + [
        "MOV R72, R4", "MOV R73, R4", "CS2R.32 R72, SRZ", "ISETP.NE.AND P0, PT, R72, RZ, PT"] + p0end),
        SIG1, {}, "strict_pass"))
    cases.append(("cs2r_64_secret_guard_taints_hi_branch", mk("k", SECRET_LOAD + [
        "ISETP.NE.AND P2, PT, R4, RZ, PT", "MOV R72, RZ", "MOV R73, RZ", "@P2 CS2R R72, SRZ",
        "ISETP.NE.AND P0, PT, R73, RZ, PT"] + p0end), SIG1, {"guard": 1, "branch": 1}, False))
    cases.append(("cs2r_64_clock_varying_hi_branch", mk("k", SECRET_LOAD + [
        "MOV R20, RZ", "MOV R21, RZ", "CS2R R20, SR_CLOCKLO",
        "ISETP.NE.AND P0, PT, R21, RZ, PT"] + arm2), SIG1, {"branch": 1}, False))
    cases.append(("cs2r_odd_reg_keeps_next_taint_branch", mk("k", SECRET_LOAD + [
        "MOV R73, R4", "MOV R74, R4", "CS2R R73, SRZ", "ISETP.NE.AND P0, PT, R74, RZ, PT"] + p0end),
        SIG1, {"branch": 1}, False))
    ok = True
    for name, text, sig, want, expect in cases:
        kern = parse_sass(text)
        insns, labels = kern["k"]
        r = analyze(insns, labels, sig)
        exact = all(r.counts[c] == want.get(c, 0) for c in CLASSES)
        fatal = FATAL_STRICT if expect in ("strict", "strict_pass") else FATAL_DEFAULT
        passed, _, _ = run(kern, [sig], fatal, 0)
        verdict_ok = (passed == (expect in (True, "strict_pass"))) and exact and r.insns > 0
        ok &= verdict_ok
        print(f"SELFTEST {'ok' if verdict_ok else 'WRONG'} {name} insns={r.insns} "
              + " ".join(f"{c}={r.counts[c]}" for c in CLASSES) + f" verdict={'PASS' if passed else 'FAIL'}")
    # control: no kernel matched must fail closed
    passed, _, _ = run(parse_sass(mk("k", CLEAN)), [Sig.parse("nomatch:ptr=0x210")], FATAL_DEFAULT, 0)
    ok &= not passed
    print(f"SELFTEST {'ok' if not passed else 'WRONG'} no_sig_match_fails_closed")
    extra = 1
    for name, items, keep in (("cfg_canonical_bssy_no_skip_edge", benign, False),
                              ("cfg_noncanonical_bssy_keeps_skip_edge", noncanon, True)):
        insns, labels = parse_sass(mk("k", items))["k"]
        i = next(k for k, ins in enumerate(insns) if ins.root == "BSSY")
        t = next(k for k, ins in enumerate(insns) if ins.addr == int(insns[i].ops[-1], 16))
        got = build_cfg(insns, labels, Result())[i]
        good = t != i + 1 and got == (sorted({i + 1, t}) if keep else [i + 1])
        ok &= good
        extra += 1
        print(f"SELFTEST {'ok' if good else 'WRONG'} {name} bssy_succ={got} target={t}")
    insns, labels = parse_sass(mk("k", ["@!PT EXIT", "@!PT BRA @x", "@!UPT BRA @x", "NOP", ("label", "x"),
                                        "EXIT"]))["k"]
    got = build_cfg(insns, labels, Result())[:3]
    good = got == [[1], [2], [3]]
    ok &= good
    extra += 1
    print(f"SELFTEST {'ok' if good else 'WRONG'} cfg_never_falls_through succ={got}")
    insns, labels = parse_sass(mk("k", shared))["k"]
    succ = build_cfg(insns, labels, Result())
    tg = sorted(k for k, ins in enumerate(insns) for b in insns if b.root == "BSSY" and int(b.ops[-1], 16) == ins.addr)
    j = next(k for k, ins in enumerate(insns) if ins.root == "BSYNC")
    good = len(tg) == 2 and set(tg) <= set(succ[j])
    ok &= good
    extra += 1
    print(f"SELFTEST {'ok' if good else 'WRONG'} cfg_shared_bsync_widened bsync_succ={succ[j]} targets={tg}")
    # dropping BSSY -> T edges must leave every instruction reached as before
    n_bssy = n_same = 0
    for _, text, _, _, _ in cases:
        insns, labels = parse_sass(text)["k"]
        succ = build_cfg(insns, labels, Result())
        wide = [list(s) for s in succ]
        for i, ins in enumerate(insns):
            if norm_root(ins.root) == "BSSY":
                n_bssy += 1
                wide[i].append(next(k for k, x in enumerate(insns) if x.addr == int(ins.ops[-1], 16)))
        n_same += all(reaches(succ, 0, k) == reaches(wide, 0, k) for k in range(len(insns)))
    good = n_bssy > 0 and n_same == len(cases)
    ok &= good
    extra += 1
    print(f"SELFTEST {'ok' if good else 'WRONG'} cfg_skip_drop_keeps_reach kernels={n_same}/{len(cases)} "
          f"bssy={n_bssy}")
    print(f"SASS_TAINT_SELFTEST {'PASS' if ok else 'FAIL'} cases={len(cases) + extra}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sass", help="cuobjdump -sass text file ('-' = stdin)")
    ap.add_argument("--cubin", help="cubin or fatbin: runs cuobjdump -sass")
    ap.add_argument("--sig", action="append", default=[], help="NAME:ptr=0x210,0x218;val=0x220")
    ap.add_argument("--rules", default=",".join(FATAL_DEFAULT), help="fatal classes (default branch,spill)")
    ap.add_argument("--strict", action="store_true", help="also fail on index, guard, varlat")
    ap.add_argument("--show", type=int, default=20, help="violation lines per kernel")
    ap.add_argument("--selftest", "--self-test", dest="selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cubin:
        text = subprocess.run(["cuobjdump", "-sass", a.cubin], check=True, capture_output=True, text=True).stdout
    elif a.sass and a.sass != "-":
        text = open(a.sass).read()
    else:
        text = sys.stdin.read()
    if not a.sig:
        print("TAINT_FAIL no --sig row given (fail closed)")
        return 2
    fatal = FATAL_STRICT if a.strict else tuple(x for x in a.rules.split(",") if x)
    bad = [x for x in fatal if x not in CLASSES]
    if bad:
        print(f"unknown rule {bad}")
        return 2
    ok, lines, _ = run(parse_sass(text), [Sig.parse(s) for s in a.sig], fatal, a.show)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
