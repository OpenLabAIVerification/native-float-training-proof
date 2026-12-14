#!/usr/bin/env bash
# Parameterized Scaleway H100 instance helper for GPU training.
# Author: Deepak Buddha.
#
# Requires: `scw` CLI authenticated and SCW_PROJECT_ID set in environment.
# Usage:
#   scaleway.sh list [--zone fr-par-2]
#   scaleway.sh stock [--zone fr-par-2]
#   scaleway.sh create --name fasr-train-h100 [--zone fr-par-2] [--type H100-1-80G] [--root-gb 250]
#   scaleway.sh terminate --id <SERVER_ID> [--zone fr-par-2]
set -euo pipefail

SCW=${SCW:-scw}
CMD=${1:-help}
shift || true
ZONE="${SCW_ZONE:-fr-par-2}"

die() { echo "ERROR: $*" >&2; exit 2; }
command -v "$SCW" >/dev/null 2>&1 || die "scw CLI not found (install official binary from scaleway.com)"

case "$CMD" in
  list)
    while [ $# -gt 0 ]; do
      case "$1" in --zone) ZONE=$2; shift 2;; *) die "unknown option $1";; esac
    done
    [ -n "${SCW_PROJECT_ID:-}" ] || die "Set SCW_PROJECT_ID in environment."
    "$SCW" instance server list "zone=$ZONE" "project-id=$SCW_PROJECT_ID"
    ;;
  stock)
    while [ $# -gt 0 ]; do
      case "$1" in --zone) ZONE=$2; shift 2;; *) die "unknown option $1";; esac
    done
    "$SCW" instance server-type list "zone=$ZONE" | grep -E "NAME|H100|L40S" || true
    ;;
  create)
    [ -n "${SCW_PROJECT_ID:-}" ] || die "Set SCW_PROJECT_ID in environment."
    NAME="fasr-train-h100"
    TYPE="H100-1-80G"
    IMAGE="ubuntu_noble_gpu_os_12"
    ROOT_GB="250"
    while [ $# -gt 0 ]; do
      case "$1" in
        --name) NAME=$2; shift 2;;
        --zone) ZONE=$2; shift 2;;
        --type) TYPE=$2; shift 2;;
        --image) IMAGE=$2; shift 2;;
        --root-gb) ROOT_GB=$2; shift 2;;
        *) die "unknown option $1";;
      esac
    done
    "$SCW" instance server create \
      "zone=$ZONE" "project-id=$SCW_PROJECT_ID" \
      "name=$NAME" "type=$TYPE" "image=$IMAGE" \
      "root-volume=sbs:${ROOT_GB}GB" ip=new
    ;;
  terminate)
    ID=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --id) ID=$2; shift 2;;
        --zone) ZONE=$2; shift 2;;
        *) die "unknown option $1";;
      esac
    done
    [ -n "$ID" ] || die "pass --id <SERVER_ID>"
    "$SCW" instance server terminate "zone=$ZONE" "$ID" with-ip=true with-block=true
    ;;
  *)
    sed -n '2,10p' "$0"
    ;;
esac
