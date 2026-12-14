#!/usr/bin/env bash
# Planted-mutant gate for 1 TV kernel (fail closed).
#
# Usage: mutants.sh <arch sm_90|sm_120> <scratch_dir> <K> <kat_dir> [name regex]
#   scratch_dir  its last path part must start with 'mut' (it is emptied per mutant)
#   K            kernel tag (fp32_rne, ce_grad, ...): harness cuda/tv/<K>_harness.cu,
#                gate line TV_<K upper>_GATE
#   kat_dir      as for gate.sh (configs come from <kat_dir>/<K>.configs)
# The mutant list is $TV_MUTANTS_FILE, else cuda/tv/<K>.mutants: 1 line each,
#   name~file~sed-expression        (file relative to cuda/, '#' comments)
# Rules for each line:
#   * the expression names a source anchor 'PIN_<NAME>' and that anchor must be
#     in the file (TV_MUT_ALLOW_UNANCHORED=1 relaxes the anchor rule);
#   * the edit must change the file;
#   * the mutant must build (a build error is MUTANT_BUILDFAIL, a FAIL, unless
#     TV_MUT_BUILD_KILLS=1);
#   * the mutant is KILLED only if gate.sh (configs only) exits non-zero AND the
#     harness printed a 'TV_<K>_KAT FAIL' or 'CHECK FAIL' line (a crash alone is
#     MUTANT_UNCLEAR, a FAIL).
# A control copy with no edit must pass the whole gate first (TV_MUT_CONTROL_ONLY_CONFIGS=1:
# configs only). An empty list is a FAIL.
# Last line: MUTANT_GATE PASS | MUTANT_GATE FAIL
set -u
here=$(cd "$(dirname "$0")" && pwd)
src=$(dirname "$here")
[ $# -ge 4 ] || { sed -n '2,24p' "$0"; exit 2; }
arch=$1; scr=$2; k=$3; kat=$4; filt=${5:-.}
case "$k" in *[!a-z0-9_]*|"") echo "mutants.sh: bad kernel tag '$k'"; exit 2;; esac
ku=$(echo "$k" | tr '[:lower:]' '[:upper:]')
case "$(basename "$scr")" in mut*) ;; *) echo "scratch dir must be a mut* dir"; exit 77;; esac
list=${TV_MUTANTS_FILE:-$here/$k.mutants}
[ -f "$list" ] || { echo "no mutant list $list"; echo "MUTANT_GATE FAIL"; exit 1; }
mkdir -p "$scr"

fail=0; killed=0; total=0
# control
d="$scr/control"; rm -rf "$d"; mkdir -p "$d/cuda"
cp -r "$here" "$src/c2p" "$src/fasr" "$d/cuda/"
if ! bash "$d/cuda/tv/build.sh" "$arch" "$d/bin" "$k" > "$d/build.log" 2>&1; then
  echo "CONTROL_BUILD_FAIL (see $d/build.log)"; echo "MUTANT_GATE FAIL"; exit 1
fi
if [ "${TV_MUT_CONTROL_ONLY_CONFIGS:-0}" = 1 ]; then
  TV_GATE_ONLY_CONFIGS=1 bash "$here/gate.sh" "$k" "$d/bin" "$kat" > "$d/gate.log" 2>&1
else
  bash "$here/gate.sh" "$k" "$d/bin" "$kat" > "$d/gate.log" 2>&1
fi
if [ $? = 0 ] && grep -q "^TV_${ku}_GATE PASS" "$d/gate.log"; then echo "CONTROL_PASS"
else echo "CONTROL_FAIL (see $d/gate.log)"; echo "MUTANT_GATE FAIL"; exit 1; fi

while IFS= read -r spec; do
  case "$spec" in ""|"#"*) continue;; esac
  IFS='~' read -r name file expr <<<"$spec"
  case "$name" in *[!A-Za-z0-9_]*|"") echo "MUTANT_BADNAME [$name]"; fail=1; continue;; esac
  [[ "$name" =~ ^($filt) ]] || continue
  total=$((total + 1))
  anchors=$(echo "$expr" | grep -oE 'PIN_[A-Z0-9_]+' | sort -u)
  if [ -z "$anchors" ] && [ "${TV_MUT_ALLOW_UNANCHORED:-0}" != 1 ]; then
    echo "MUTANT_NOANCHOR $name (no PIN_ name in the expression)"; fail=1; continue
  fi
  miss=0
  for a in $anchors; do grep -q "$a" "$src/$file" 2>/dev/null || { echo "MUTANT_NOANCHOR $name ($a not in $file)"; miss=1; }; done
  [ $miss = 0 ] || { fail=1; continue; }
  d="$scr/$name"; rm -rf "$d"; mkdir -p "$d/cuda"
  cp -r "$here" "$src/c2p" "$src/fasr" "$d/cuda/"
  sed -i.orig -e "$expr" "$d/cuda/$file"
  if cmp -s "$d/cuda/$file" "$d/cuda/$file.orig"; then echo "MUTANT_NOAPPLY $name"; fail=1; continue; fi
  if ! bash "$d/cuda/tv/build.sh" "$arch" "$d/bin" "$k" > "$d/build.log" 2>&1; then
    if [ "${TV_MUT_BUILD_KILLS:-0}" = 1 ]; then
      echo "MUTANT_KILLED $name (build)"; killed=$((killed + 1))
    else
      echo "MUTANT_BUILDFAIL $name (see $d/build.log)"; fail=1
    fi
    continue
  fi
  TV_GATE_ONLY_CONFIGS=1 bash "$here/gate.sh" "$k" "$d/bin" "$kat" > "$d/gate.log" 2>&1
  rc=$?
  if [ $rc != 0 ] && grep -qE "^(TV_${ku}_KAT FAIL|CHECK FAIL)" "$d/gate.log"; then
    nbad=$(grep -c '^CHECK FAIL' "$d/gate.log")
    echo "MUTANT_KILLED $name rc=$rc failed_checks=$nbad first=$(grep -m1 -E '^(CHECK FAIL|TV_.*_KAT FAIL)' "$d/gate.log" | cut -c1-90)"
    killed=$((killed + 1))
  elif [ $rc != 0 ]; then
    echo "MUTANT_UNCLEAR $name rc=$rc (failed without a KAT FAIL line)"; fail=1
  else
    echo "MUTANT_SURVIVED $name"; fail=1
  fi
done < "$list"

echo "MUTANTS killed=$killed/$total arch=$arch"
if [ $total = 0 ]; then echo "no mutant matched (empty list or filter)"; fail=1; fi
[ $fail = 0 ] && [ $killed = $total ] && echo "MUTANT_GATE PASS" || echo "MUTANT_GATE FAIL"
[ $fail = 0 ] && [ $killed = $total ] && [ $total -gt 0 ]
