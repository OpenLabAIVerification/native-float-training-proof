#!/usr/bin/env bash
# Parameterized RunPod GPU pod helper for GPU training (no hardcoded secrets).
# Author: Deepak Buddha.
#
# Requires: RUNPOD_API_KEY in environment (and curl + python3).
# Usage:
#   runpod.sh list
#   runpod.sh create --name fasr-train-h100 [--gpu "NVIDIA H100 80GB HBM3"] [--disk 250] [--image ...]
#   runpod.sh get    --id <POD_ID>      # status and SSH host/port
#   runpod.sh delete --id <POD_ID>
# Disable inherited tracing before inspecting credentials.
set +x
set -euo pipefail

API="https://api.runpod.io/v2"
CMD=${1:-help}
shift || true

die() { echo "ERROR: $*" >&2; exit 2; }
require_key() {
  [ -n "${RUNPOD_API_KEY:-}" ] || die "Set RUNPOD_API_KEY in your environment first."
}

# curl reads authorization from stdin, never its argument vector. Remove the
# inherited variable before spawning curl. Builtin printf does not spawn a
# credential-bearing child; --disable prevents ~/.curlrc from enabling traces.
api_request() {
  require_key
  case "$RUNPOD_API_KEY" in
    *$'\r'*|*$'\n'*) die "RUNPOD_API_KEY must be a single line";;
  esac
  local authorization="Authorization: Bearer $RUNPOD_API_KEY"
  local api_key="$RUNPOD_API_KEY"
  unset RUNPOD_API_KEY
  builtin printf '%s\n' "$authorization" | curl --disable -fsS --header @- "$@"
  RUNPOD_API_KEY="$api_key"
}

case "$CMD" in
  list)
    require_key
    api_request "$API/pods" | python3 -m json.tool
    ;;
  create)
    require_key
    NAME="fasr-train-h100"
    GPU="NVIDIA H100 80GB HBM3"
    DISK="250"
    IMAGE="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
    PUBKEY_FILE="${SSH_PUBLIC_KEY_FILE:-$HOME/.ssh/id_ed25519.pub}"
    while [ $# -gt 0 ]; do
      case "$1" in
        --name) NAME=$2; shift 2;;
        --gpu) GPU=$2; shift 2;;
        --disk) DISK=$2; shift 2;;
        --image) IMAGE=$2; shift 2;;
        --pubkey) PUBKEY_FILE=$2; shift 2;;
        *) die "unknown option $1";;
      esac
    done
    PUBKEY=""
    [ -f "$PUBKEY_FILE" ] && PUBKEY=$(cat "$PUBKEY_FILE")
    PAYLOAD=$(python3 - "$NAME" "$GPU" "$DISK" "$IMAGE" "$PUBKEY" << 'PY'
import json, sys
name, gpu, disk, image, pub = sys.argv[1:6]
body = {
    "name": name,
    "image": image,
    "gpu": {"id": gpu, "count": 1, "minCudaVersion": "12.8"},
    "cloud": "SECURE",
    "disk": int(disk),
    "ports": ["22/tcp"],
    "startSsh": True,
    "env": {"PUBLIC_KEY": pub} if pub else {},
}
print(json.dumps(body))
PY
)
    echo "Creating RunPod pod '$NAME' ($GPU, ${DISK}GB disk, image $IMAGE)..."
    api_request -X POST "$API/pods" \
      -H "Content-Type: application/json" \
      -d "$PAYLOAD" | python3 -m json.tool
    ;;
  get)
    require_key
    POD_ID=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --id) POD_ID=$2; shift 2;;
        *) die "unknown option $1";;
      esac
    done
    [ -n "$POD_ID" ] || die "pass --id <POD_ID>"
    api_request "$API/pods/$POD_ID" \
      | python3 -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps({k: d.get(k) for k in ("id", "name", "status", "cost", "cudaVersion", "ssh")}, indent=2))'
    ;;
  delete)
    require_key
    POD_ID=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --id) POD_ID=$2; shift 2;;
        *) die "unknown option $1";;
      esac
    done
    [ -n "$POD_ID" ] || die "pass --id <POD_ID>"
    api_request -X DELETE "$API/pods/$POD_ID"
    echo "Deleted RunPod pod $POD_ID. Verify absence with: bash $0 list"
    ;;
  *)
    sed -n '2,11p' "$0"
    ;;
esac
