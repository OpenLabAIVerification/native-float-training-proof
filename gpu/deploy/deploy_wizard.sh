#!/usr/bin/env bash
# Interactive GPU deployment and bootstrap wizard for GPU training.
# Author: Deepak Buddha.
#
# Supports:
#   1) RunPod (1x NVIDIA H100 80GB HBM3 SXM via RunPod REST API v1)
#   2) Scaleway (H100 instance via scw CLI)
#   3) Existing SSH GPU host (user-supplied user@host[:port])
#   4) Local GPU machine (current Linux host with H100 sm_90)
#
# Usage:
#   bash deploy/deploy_wizard.sh
#   bash deploy/deploy_wizard.sh --target local --work-dir /tmp/fasr_work --dry-run
#   bash deploy/deploy_wizard.sh --target ssh --ssh-target root@host --ssh-port 22 --work-dir /workspace/gpu
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
TARGET=""
SSH_TARGET=""
SSH_PORT="22"
SSH_KEY=""
WORK_DIR=""
DRY_RUN=0

usage() {
  sed -n '2,15p' "$0"
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --target) TARGET=$2; shift 2;;
    --ssh-target) SSH_TARGET=$2; shift 2;;
    --ssh-port) SSH_PORT=$2; shift 2;;
    --ssh-key) SSH_KEY=$2; shift 2;;
    --work-dir) WORK_DIR=$2; shift 2;;
    --dry-run) DRY_RUN=1; shift;;
    -h|--help) usage;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

echo "============================================================"
echo "  GPU Training Deployment & Environment Setup Wizard"
echo "============================================================"
echo "Hardware requirement: 1x NVIDIA H100 80GB (sm_90), CUDA 12.8+, 100 GB disk."
echo ""

if [ -z "$TARGET" ]; then
  echo "Select your GPU deployment source:"
  echo "  1) RunPod (1x H100 80GB HBM3 SXM, ~\$4.39/hr Secure Cloud)"
  echo "  2) Scaleway (1x H100-1-80G via scw CLI)"
  echo "  3) Existing SSH GPU host (bring your own H100 over SSH)"
  echo "  4) Local GPU machine (bootstrap this machine directly)"
  read -r -p "Choice [1-4]: " choice
  case "$choice" in
    1) TARGET="runpod";;
    2) TARGET="scaleway";;
    3) TARGET="ssh";;
    4) TARGET="local";;
    *) echo "Invalid selection: $choice" >&2; exit 2;;
  esac
fi

run_cmd() {
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[DRY-RUN] $*"
  else
    "$@"
  fi
}

print_next_steps() {
  local dir=$1 prefix=$2
  echo ""
  echo "============================================================"
  echo "  Deployment Ready! Next Steps:"
  echo "============================================================"
  [ -n "$prefix" ] && echo "  Connect:  $prefix"
  echo "  1. Enter workspace:  cd $dir && source .venv/bin/activate && export PATH=/usr/local/cuda/bin:\$PATH"
  echo "  2. Build binaries:   bash scripts/build.sh --profile release"
  echo "  3. Prepare data:     python3 experimental_setup/setup_data.py --dataset tinystories --out-dir $dir/artifacts/data"
  echo "  4. Export model:     python3 experimental_setup/setup_model.py --out-dir $dir/artifacts/model --tokenizer $dir/artifacts/data/tokenizer.model --verify"
  echo "  5. Approve data:    Set APPROVED_TRAIN_SHA256 to the registrar-approved train.bin digest."
  echo "     Registration:   mkdir -p $dir/verifier-registration (keep it outside the prover output)."
  echo "  6. Run M1 + M2:     bash scripts/run_m1_m2.sh --steps 2 --model-dir $dir/artifacts/model --data $dir/artifacts/data/train.bin --approved-train-sha256 \"\$APPROVED_TRAIN_SHA256\" --registration-out $dir/verifier-registration/m2.reg --out $dir/artifacts/run_m2"
  echo "  7. Replay proofs:   target/release/tv_m2_verify --f8-epoch $dir/artifacts/run_m2 --registration $dir/verifier-registration/m2.reg"
  echo "  8. Profile (nsys):  bash scripts/profile_nsys_ncu.sh --mode nsys --model-dir $dir/artifacts/model --data $dir/artifacts/data/train.bin --out $dir/artifacts/prof"
  echo "  9. Taint + Sanitizer:bash scripts/run_taint_sanitizer.sh --work $dir/artifacts/taint_san --model-dir $dir/artifacts/model --data $dir/artifacts/data/train.bin"
  echo "============================================================"
}

sync_and_bootstrap_ssh() {
  local target=$1 port=$2 key=$3 rdir=$4
  local ssh_opts=(-o StrictHostKeyChecking=accept-new -p "$port")
  local scp_opts=(-o StrictHostKeyChecking=accept-new -P "$port")
  if [ -n "$key" ]; then
    ssh_opts+=(-i "$key")
    scp_opts+=(-i "$key")
  fi
  echo ">>> Checking SSH connectivity to $target:$port ..."
  run_cmd ssh "${ssh_opts[@]}" "$target" "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"
  echo ">>> Syncing GPU training to $target:$rdir ..."
  run_cmd ssh "${ssh_opts[@]}" "$target" "mkdir -p '$rdir'"
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[DRY-RUN] python3 '$HERE/package_source.py' | ssh ${ssh_opts[*]} '$target' \"tar -C '$rdir' -xzf -\""
  else
    python3 "$HERE/package_source.py" \
      | ssh "${ssh_opts[@]}" "$target" "tar -C '$rdir' -xzf -"
  fi
  echo ">>> Bootstrapping Rust, uv, nvcc_cache, and profiling tools on $target ..."
  run_cmd ssh "${ssh_opts[@]}" "$target" "bash '$rdir/deploy/providers/ssh_bootstrap.sh' --work-dir '$rdir'"
  local conn="ssh"
  [ -n "$key" ] && conn="$conn -i $key"
  [ "$port" != "22" ] && conn="$conn -p $port"
  conn="$conn $target"
  print_next_steps "$rdir" "$conn"
}

case "$TARGET" in
  local)
    WORK_DIR=${WORK_DIR:-$ROOT}
    if [ "$WORK_DIR" != "$ROOT" ]; then
      echo ">>> Syncing GPU training to local work directory $WORK_DIR ..."
      run_cmd mkdir -p "$WORK_DIR"
      if [ "$DRY_RUN" -eq 1 ]; then
        echo "[DRY-RUN] python3 '$HERE/package_source.py' | tar -C '$WORK_DIR' -xzf -"
      else
        python3 "$HERE/package_source.py" | tar -C "$WORK_DIR" -xzf -
      fi
    fi
    echo ">>> Bootstrapping local GPU machine in $WORK_DIR ..."
    run_cmd bash "$HERE/providers/ssh_bootstrap.sh" --work-dir "$WORK_DIR"
    print_next_steps "$WORK_DIR" ""
    ;;
  ssh)
    if [ -z "$SSH_TARGET" ]; then
      read -r -p "SSH target (e.g. root@203.0.113.10): " SSH_TARGET
      read -r -p "SSH port [22]: " in_port
      SSH_PORT=${in_port:-22}
      read -r -p "SSH private key path (optional, Enter for default): " SSH_KEY
    fi
    if [ -z "$WORK_DIR" ]; then
      read -r -p "Remote work directory [/workspace/gpu]: " in_dir
      WORK_DIR=${in_dir:-/workspace/gpu}
    fi
    sync_and_bootstrap_ssh "$SSH_TARGET" "$SSH_PORT" "$SSH_KEY" "$WORK_DIR"
    ;;
  runpod)
    echo ">>> RunPod provisioning (Secure Cloud 1x NVIDIA H100 80GB HBM3 SXM)"
    echo "    Requires RUNPOD_API_KEY in environment."
    read -r -p "Pod name [fasr-train-h100]: " pod_name
    pod_name=${pod_name:-fasr-train-h100}
    read -r -p "Disk size GB [250]: " disk_gb
    disk_gb=${disk_gb:-250}
    read -r -p "Estimated cost ~\$4.39/hr (confirm live price on RunPod console). Proceed? [y/N]: " yn
    [[ "$yn" =~ ^[Yy]$ ]] || { echo "Aborted before provisioning."; exit 0; }
    run_cmd bash "$HERE/providers/runpod.sh" create --name "$pod_name" --disk "$disk_gb"
    echo ""
    echo "Get the SSH address (ssh.direct) once the status is RUNNING:"
    echo "  bash deploy/providers/runpod.sh get --id <POD_ID>"
    echo "Then re-run:"
    echo "  bash deploy/deploy_wizard.sh --target ssh --ssh-target root@<POD_IP> --ssh-port <PORT>"
    ;;
  scaleway)
    echo ">>> Scaleway provisioning (H100-1-80G via scw CLI)"
    echo "    Requires scw CLI configured and SCW_PROJECT_ID exported."
    read -r -p "Server name [fasr-train-h100]: " srv_name
    srv_name=${srv_name:-fasr-train-h100}
    read -r -p "Zone [fr-par-2]: " zone
    zone=${zone:-fr-par-2}
    read -r -p "Root volume GB [250]: " root_gb
    root_gb=${root_gb:-250}
    read -r -p "Confirm billable Scaleway H100-1-80G creation in $zone? [y/N]: " yn
    [[ "$yn" =~ ^[Yy]$ ]] || { echo "Aborted before provisioning."; exit 0; }
    run_cmd bash "$HERE/providers/scaleway.sh" create --name "$srv_name" --zone "$zone" --root-gb "$root_gb"
    echo ""
    echo "Once booted, sync and bootstrap with:"
    echo "  bash deploy/deploy_wizard.sh --target ssh --ssh-target root@<SERVER_IP>"
    ;;
  *)
    echo "Unsupported --target: $TARGET (expected local|ssh|runpod|scaleway)" >&2
    exit 2
    ;;
esac
