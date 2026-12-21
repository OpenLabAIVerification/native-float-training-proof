"""Replay the private one-step Nano H100 control and two producer regressions."""

import argparse
import hashlib
import subprocess
from pathlib import Path


# Require the exact inner failure. The registered runner also reports setup
# failures as StepRunner, and a broken archive could fail at a much earlier check.
CASES = {
    "canonical": None,
    "row255": ("HeadB3", "C2' opening {11, 12}: Refusal { site: ScReduce,"),
    "gate_order": ("Main0xB8", "site C2p(ScReduce)"),
}
BUILD = "[VERIFIER-BUILD] stmt_dev=true test_support=false"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.digest()


def check_receipt(case, mode, code, output):
    lines = output.splitlines()
    refused = [line for line in lines if line.startswith("REFUSED ")]
    expected = CASES[case]
    if lines.count(BUILD) != 1:
        return False
    if expected is None:
        if code or refused:
            return False
        if mode == "step":
            prefix = "TV_F8_STEP VERIFIED step=1 "
            fields = ("archive=TVF8STPC", "pins=3/3", "masked_loss_row=1/1",
                      "b3_wgrad_claims=342/342", "floor_br14_blocks=9/9")
        else:
            prefix = "TV_F8_EPOCH_VERIFY OK steps=1 "
            fields = ("statements=1/1", "proofs_opened=1/1", "opened_steps=[1]",
                      "dataset=slots_distinct=1/1")
            if not any(line.startswith("TV_F8_EPOCH VERIFIED") for line in lines):
                return False
        receipts = [line.split() for line in lines if line.startswith(prefix)]
        return len(receipts) == 1 and set(fields).issubset(receipts[0])

    site, detail = expected
    prefix = f"REFUSED F8Step {site} (0xB8 verification failed "
    if mode == "epoch":
        prefix = "REFUSED F8Step StepRunner (step 1: " + prefix
    return (code == 1 and len(refused) == 1 and refused[0].startswith(prefix)
            and detail in refused[0] and " VERIFIED" not in output
            and "TV_F8_EPOCH_VERIFY OK" not in output)


def replay(verifier, root):
    program = digest(verifier)
    schedule = None
    seen = set()
    for case, expected in CASES.items():
        base = root / case
        reg = base / "initial.registration"
        proof = base / "proof"
        archive = proof / "step0001.tvf8"
        files = (reg, archive, proof / "step0001.f8stm")
        before = tuple(map(digest, files))
        rows = reg.read_text().splitlines()
        if (len(rows) != 6 or rows[0] != "NANO_F9_REGISTRATION_V1" or rows[4] != "1"
                or len(rows[5].split()) != 2 or rows[5].split()[0] != "0"):
            raise SystemExit(f"{case}: expected a one-step registration for slot 0")
        current = (rows[1], rows[3], rows[5])
        if schedule is not None and current != schedule:
            raise SystemExit(f"{case}: different dataset or batch")
        schedule = current
        with archive.open("rb") as f:
            if f.read(8) != b"TVF8STPC" or before[1] in seen:
                raise SystemExit(f"{case}: expected a distinct TVF8STPC archive")
        seen.add(before[1])
        commands = {
            "epoch": ["--f8-epoch", proof, "--registration", reg],
            "step": ["--f8-step", archive, "--expect-or14-in", rows[2],
                     "--expect-batch", rows[5].split()[1], "--expect-dataset-root", rows[3]],
        }
        for mode, args in commands.items():
            result = subprocess.run([verifier, *args], capture_output=True, text=True, env={},
                                    stdin=subprocess.DEVNULL, timeout=300)
            if digest(verifier) != program or tuple(map(digest, files)) != before:
                raise SystemExit(f"{case}: verifier or input changed during replay")
            if not check_receipt(case, mode, result.returncode, result.stdout):
                raise SystemExit(f"{case}/{mode}: unexpected receipt (exit {result.returncode})")
        outcome = f"rejected at {expected[0]}" if expected else "accepted"
        print(f"{case}: {outcome} on both registered and direct verification", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", type=Path, required=True, help="Standalone tv_m2_verify")
    parser.add_argument("--fixtures", type=Path, required=True, help="Private fixture directory")
    args = parser.parse_args()
    replay(args.verifier.resolve(), args.fixtures.resolve())
