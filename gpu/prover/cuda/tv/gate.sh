#!/usr/bin/env bash
# KAT byte gate for 1 TV harness on this box's GPU. Author: Deepak Buddha
# (Lane 6). Form of cuda/c2p/gate.sh; fail closed.
#
# Usage: gate.sh <K> <bin> <kat_dir> [flags~checks_ok ...]
#   K        kernel tag, lower case (fp32_rne, ce_grad, scatter_add, ...); the
#            gate line is TV_<K upper>_GATE
#   bin      the harness built by cuda/tv/build.sh
#   kat_dir  the pinned KAT files and the gate lists below
#   specs    each 'flags~N': run `bin kat <kat_dir> flags`, which must print
#            exactly 1 'TV_<K>_KAT PASS checks_ok=N checks_bad=0', no
#            'CHECK FAIL' line, exit 0. N must be above 0. With no specs the
#            gate reads <kat_dir>/<K>.configs (1 spec per line, '#' comments).
#
# Checks, in order (each a FAIL when it cannot run):
#   1. device: compute capability of every GPU is the one of TV_ARCH (default
#      sm_90); the GPU twin must be byte-equal on sm_90. TV_GATE_ANY_GPU=1 skips.
#   2. pins: cuda/tv/kat_pins.sh if present, else <kat_dir>/PINS.sha256
#      ('<sha256>  <file>' lines) must list every *.txt of the dir and match.
#   3. configs: the specs above.
#   4. own checks: <kat_dir>/<K>.selfs, 1 argument list per line; each run must
#      print a line 'TV_<K>_SELF ... PASS' (optional file).
#   5. negative controls: <kat_dir>/<K>.negs, lines 'file~sed-expression~want':
#      the edited copy of the KAT dir must make `bin kat` exit non-zero with a
#      'CHECK FAIL <want> ' line, and the edit must change the file. At least
#      1 line is required (TV_GATE_NO_NEG=1 skips, for a harness without a
#      KAT dir of its own).
# TV_GATE_ONLY_CONFIGS=1 runs step 3 only (used by mutants.sh).
# Last line: TV_<K>_GATE PASS | TV_<K>_GATE FAIL
set -u
[ $# -ge 3 ] || { sed -n '2,29p' "$0"; exit 2; }
k=$1; bin=$2; kat=$3; shift 3
case "$k" in *[!a-z0-9_]*|"") echo "gate.sh: bad kernel tag '$k'"; exit 2;; esac
ku=$(echo "$k" | tr '[:lower:]' '[:upper:]')
here=$(cd "$(dirname "$0")" && pwd)
rc=0
only=${TV_GATE_ONLY_CONFIGS:-0}
arch=${TV_ARCH:-sm_90}

fail() { echo "GATE $1"; rc=1; }
[ -x "$bin" ] || { echo "TV_${ku}_GATE FAIL binary not executable: $bin"; exit 1; }
[ -d "$kat" ] || { echo "TV_${ku}_GATE FAIL no KAT dir: $kat"; exit 1; }

specs=("$@")
if [ ${#specs[@]} -eq 0 ] && [ -f "$kat/$k.configs" ]; then
  while IFS= read -r l; do
    case "$l" in ""|"#"*) continue;; esac
    specs+=("$l")
  done < "$kat/$k.configs"
fi
[ ${#specs[@]} -gt 0 ] || { echo "TV_${ku}_GATE FAIL no configs (give specs or $kat/$k.configs)"; exit 1; }

sha() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -c1-64; else shasum -a 256 "$1" | cut -c1-64; fi; }

if [ "$only" != 1 ]; then
  # 1. device
  if [ "${TV_GATE_ANY_GPU:-0}" != 1 ]; then
    want_cc=$(echo "${arch#sm_}" | sed -E 's/^([0-9]+)([0-9])$/\1.\2/')
    caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' \r')
    if [ -z "$caps" ]; then fail "DEVICE FAIL nvidia-smi gave no compute capability"
    elif [ -n "$(echo "$caps" | grep -v "^$want_cc$")" ]; then fail "DEVICE FAIL compute_cap=[$(echo $caps)] want $want_cc ($arch)"
    else echo "device cc=$want_cc ($arch) gpus=$(echo "$caps" | wc -l | tr -d ' ')"; fi
  fi
  # 2. pins
  if [ -f "$here/kat_pins.sh" ]; then
    bash "$here/kat_pins.sh" "$kat" || fail "PINS FAIL kat_pins.sh"
  elif [ -f "$kat/PINS.sha256" ]; then
    npin=0
    while read -r h f; do
      [ -n "$h" ] || continue
      got=$(sha "$kat/$f" 2>/dev/null)
      [ -n "$got" ] && [ "$got" = "$h" ] || { echo "KAT_PIN FAIL $f got=${got:-missing}"; rc=1; }
      npin=$((npin + 1))
    done < "$kat/PINS.sha256"
    [ $npin -gt 0 ] || fail "PINS FAIL empty PINS.sha256"
    for f in "$kat"/*.txt; do
      [ -e "$f" ] || continue
      grep -qE "^[0-9a-f]{64}  *$(basename "$f")\$" "$kat/PINS.sha256" || { echo "KAT_PIN FAIL unpinned $(basename "$f")"; rc=1; }
    done
    [ $rc = 0 ] && echo "KAT_PINS OK n=$npin"
  else
    fail "PINS FAIL neither kat_pins.sh nor $kat/PINS.sha256"
  fi
fi

# 3. configs
tmp=$(mktemp); total=0; nspec=0
for spec in "${specs[@]}"; do
  cfg=${spec%~*}; want=${spec#*~}
  case "$want" in ""|*[!0-9]*|0) fail "CONFIG FAIL bad count in spec '$spec'"; continue;; esac
  "$bin" kat "$kat" $cfg > "$tmp" 2>&1
  r=$?
  grep -E "^(device|KAT |CHECK FAIL|TV_${ku}_KAT)" "$tmp" | head -n 40
  n_pass=$(grep -cE "^TV_${ku}_KAT PASS checks_ok=$want checks_bad=0( |\$)" "$tmp")
  n_fail=$(grep -c '^CHECK FAIL' "$tmp")
  if [ $r = 0 ] && [ "$n_pass" = 1 ] && [ "$n_fail" = 0 ]; then
    total=$((total + want)); nspec=$((nspec + 1))
  else
    echo "config FAIL: [$cfg] rc=$r pass_lines=$n_pass want checks_ok=$want fail_lines=$n_fail"; rc=1
  fi
done
rm -f "$tmp"

if [ "$only" != 1 ]; then
  tmp=$(mktemp)
  # 4. own checks
  if [ -f "$kat/$k.selfs" ]; then
    nown=0
    while IFS= read -r a; do
      case "$a" in ""|"#"*) continue;; esac
      "$bin" $a > "$tmp" 2>&1; r=$?
      grep -E "^TV_${ku}_SELF" "$tmp"
      if [ $r = 0 ] && grep -qE "^TV_${ku}_SELF.* PASS\$" "$tmp"; then nown=$((nown + 1)); else echo "own check FAIL: $a rc=$r"; rc=1; fi
    done < "$kat/$k.selfs"
    echo "own checks passed: $nown"
  fi
  # 5. negative controls
  nneg=0
  if [ -f "$kat/$k.negs" ]; then
    neg=$(mktemp -d)
    while IFS='~' read -r f ed want; do
      case "$f" in ""|"#"*) continue;; esac
      rm -rf "$neg"; mkdir -p "$neg"; cp "$kat"/* "$neg"/ 2>/dev/null
      sed -i.bak -e "$ed" "$neg/$f" 2>/dev/null
      rm -f "$neg"/*.bak
      if cmp -s "$kat/$f" "$neg/$f"; then echo "NEG FAIL: edit did not apply ($f)"; rc=1; continue; fi
      "$bin" kat "$neg" > "$tmp" 2>&1; r=$?
      if [ $r != 0 ] && grep -qF "CHECK FAIL $want " "$tmp"; then
        echo "NEG PASS [$want] $(grep -c '^CHECK FAIL' "$tmp") fail lines"; nneg=$((nneg + 1))
      else
        echo "NEG FAIL [$want] rc=$r"; rc=1
      fi
    done < "$kat/$k.negs"
    rm -rf "$neg"
  fi
  if [ $nneg = 0 ] && [ "${TV_GATE_NO_NEG:-0}" != 1 ]; then fail "NEG FAIL no negative control ran ($kat/$k.negs)"; fi
  rm -f "$tmp"
fi

[ $nspec -gt 0 ] || { fail "CONFIG FAIL no config passed"; }
[ $rc = 0 ] && echo "TV_${ku}_GATE PASS configs=$nspec checks_ok_total=$total" || echo "TV_${ku}_GATE FAIL"
exit $rc
