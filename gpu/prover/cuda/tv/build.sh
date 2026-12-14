#!/usr/bin/env bash
# Build 1 TV harness. Author: Deepak Buddha (Lane 6). Form of cuda/c2p/build.sh.
# Usage: build.sh <sm_90|sm_120> <out_binary> <K | harness.cu> [extra nvcc flags]
#   K names cuda/tv/<K>_harness.cu (for example fp32_rne, ce_grad, scatter_add).
# Headers come from cuda/tv, cuda/c2p and cuda/fasr. Env NVCC overrides nvcc.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
src=$(dirname "$here")
[ $# -ge 3 ] || { sed -n '2,6p' "$0"; exit 2; }
arch=$1; out=$2; k=$3; shift 3
case "$k" in
  *.cu) h=$k;;
  *) h="$here/${k}_harness.cu";;
esac
[ -f "$h" ] || { echo "build.sh: no harness $h" >&2; exit 2; }
${NVCC:-nvcc} -O3 -std=c++17 -arch="$arch" -lineinfo "$@" -I"$here" -I"$src/c2p" -I"$src/fasr" "$h" -o "$out"
