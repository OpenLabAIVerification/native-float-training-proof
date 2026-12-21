"""Exercise the control wrapper with receipt-only stand-ins. No proofs or GPU."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest


WRAPPER = Path(__file__).with_name("run_forgeries.sh")

# These programs emit canned results and placeholder files, never real proofs.
VERIFIER = r"""#!/bin/bash
set -eu
case "$1" in
  --f8-epoch)
    [[ "$3" == --registration && -f "$4" ]] || exit 2
    status="archive=TVF8STPC masked_loss_row=1/1 operand_grids=5/5"
    echo "[step 1] TV_F8_STEP VERIFIED step=1 pins=3/3 $status"
    if [[ -e "$2/legacy" ]]; then status="archive=TVF8STPB"; fi
    if [[ -e "$2/unmasked" ]]; then status="archive=TVF8STPC masked_loss_row=0/1 operand_grids=5/5"; fi
    if [[ -e "$2/partial" ]]; then status="archive=TVF8STPC masked_loss_row=1/1 operand_grids=4/5"; fi
    if [[ -e "$2/duplicate" ]]; then status="$status operand_grids=5/5"; fi
    [[ -e "$2/missing" ]] || echo "[step 2] TV_F8_STEP VERIFIED step=2 pins=3/3 $status"
    echo 'TV_F8_EPOCH VERIFIED [DEV] steps=2 proofs_opened=2/2 or14_links=1/1 |'
    exit 0;;
  --f8-step)
    case "$2" in
      */fmodel.tvf8)
        [[ "$5" == --expect-batch && "$6" == "$(printf 'c%.0s' {1..64})" ]] || exit 2
        site='F8Step Mr14Tie0xB8'
        [[ ! -e "$(dirname "$2")/../early-scale" ]] || site='F8Step DeclaredFracs57';;
      */fhyper.tvf8|*/fscale.tvf8) site='F8Step Optimizer';;
      */fmask.tvf8) site='F8Step ModelExpectation';;
      */fclipstmt.tvf8) site='F8Step StepStatement';;
      */frecaststmt.tvf8) site='F8Step Mr14In';;
      */step0001.tvf8) site='F8Step DatasetRoot';;
      *) exit 2;;
    esac;;
  --f8-chain)
    case "$3" in
      */fdup.tvf8) site='F8Handoff BatchDistinct';;
      *) site='F8Handoff Or14Link';;
    esac;;
  *) exit 2;;
esac
[[ ! -e "${2%/*}/wrong" ]] || site='F8Step ArchiveCodec'
if [[ "$site" == 'F8Step Optimizer' ]]; then
  echo "REFUSED $site (TV_OPT19 REFUSED site=fixture why=fixture)"
else
  echo "REFUSED $site (fixture)"
fi
exit 1
"""

PROVER = r"""#!/bin/bash
set -eu
if [[ "$1" == --tamper ]]; then
  if [[ "$2" == swapb8 ]]; then
    [[ "$3" == */step0001.tvf8 && "$5" == */forge_recast/step0001.tvf8 && -s "$5" ]] || exit 2
  fi
  exit 0
fi
k=${!#}
class=F-$k
if [[ "$k" == gradswap ]]; then class=F-grad-swap; fi
archive="$2/step0001.tvf8"
site=o_end/c2p
mode="$2/../.."
if [[ "$k" == recast ]]; then
  if [[ -e "$mode/early-bwd" ]]; then
    echo 'TV_F8_FORGE_CTRL name=recast class=F-recast refused=prover_side site="REFUSED F8Step LayersB3"'
    exit 1
  fi
  [[ ! -e "$mode/wrong-optimizer" ]] || site=chunk0/c2p
  [[ ! -e "$mode/also-accepted" ]] || echo 'TV_F8_STEP VERIFIED step=1'
fi
if [[ "$k" != recast || ! -e "$mode/missing-archive" ]]; then echo fixture > "$archive"; fi
hit="TV_F8_FORGE_CTRL name=$k class=$class refused=true archive=$archive site=\"REFUSED F8Step Optimizer (TV_OPT19 REFUSED site=$site why=\"ScReduce\")\""
echo "$hit"
if [[ "$k" == recast && -e "$mode/duplicate-recast" ]]; then echo "$hit"; fi
[[ ! -e "$2/../../error" ]] || exit 2
"""


class ControlReceipts(unittest.TestCase):
    def run_wrapper(self, mode):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            (run / mode).touch()
            for name, script in [("tv_m2_verify", VERIFIER), ("tv_f8_m2_prove", PROVER)]:
                path = root / name
                path.write_text(script)
                path.chmod(0o700)
            data = root / "data"
            data.write_bytes(b"fixture")
            reg = root / "trusted.reg"
            reg.write_text("\n".join([
                "NANO_F9_REGISTRATION_V1", hashlib.sha256(data.read_bytes()).hexdigest(),
                "a" * 64, "b" * 64, "2", "0 " + "c" * 64, "32 " + "d" * 64, "",
            ]))
            if mode == "changed":
                data.write_bytes(b"other")
            args = ["bash", WRAPPER, "--bin-dir", root, "--run-dir", run, "--model-dir", root, "--data", data]
            if mode != "unregistered":
                args += ["--registration", reg]
            return subprocess.run(args, capture_output=True, text=True, timeout=15)

    def test_controls_require_verified_registration(self):
        result = self.run_wrapper("ok")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("FORGERY_SUITE PASS", result.stdout)
        self.assertEqual(result.stdout.count("TV_F8_FORGE_CTRL "), 3)
        self.assertEqual(result.stdout.count("CTRL F-"), 10)
        self.assertIn("F-model-swap rc=1 first_refusal=REFUSED F8Step Mr14Tie0xB8", result.stdout)
        for mode in ("unregistered", "missing", "changed", "legacy", "unmasked", "partial", "duplicate"):
            with self.subTest(mode=mode):
                result = self.run_wrapper(mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("TV_F8_FORGE_CTRL", result.stdout)

    def test_unrelated_refusal_or_process_error_fails_suite(self):
        for mode in ("wrong", "error", "early-scale", "early-bwd", "missing-archive",
                     "wrong-optimizer", "duplicate-recast", "also-accepted"):
            with self.subTest(mode=mode):
                result = self.run_wrapper(mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("FORGERY_SUITE FAIL", result.stderr)


if __name__ == "__main__":
    unittest.main()
