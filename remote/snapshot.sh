#!/usr/bin/env bash
set -euo pipefail

# Remote snapshot script: archives /content/venv, SM-specific JIT cache, and symlink-free model weights
# to Google Drive or GCS so subsequent Colab G4/A100/H100 rebuilds skip install, download, and JIT compile.
ENV_FILE="/tmp/qwen4_remote.env"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
PERSIST_BACKEND="${PERSIST_BACKEND:-gdrive-mount}"
GCS_BUCKET="${GCS_BUCKET:-}"
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive:qwen4}"
GDRIVE_MOUNT_DIR="${GDRIVE_MOUNT_DIR:-/content/drive/MyDrive/qwen4}"

MODEL_DIR_NAME="$(echo "$MODEL_ID" | tr '/' '_')"
VENV_DIR="/content/venv"
MODEL_DIR="/content/models/${MODEL_DIR_NAME}"

GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || echo 0.0)"
GPU_CC_MAJOR="${GPU_CC%%.*}"
GPU_CC_MINOR="${GPU_CC#*.}"
SM_TAG="sm$(( ${GPU_CC_MAJOR:-0} * 10 + ${GPU_CC_MINOR:-0} ))"
JIT_FILE="jit-cache-${SM_TAG}.tar.zst"

log() {
  echo "[snapshot $(date '+%H:%M:%S')] $*"
}

# Exclusive lock prevents concurrent snapshots from corrupting archives
exec 9>/tmp/qwen4_snapshot.lock
if ! flock -n 9; then
  log "Another snapshot process is already running; exiting cleanly."
  exit 0
fi

if [[ "$PERSIST_BACKEND" == "hf-xet" ]]; then
  log "ERROR: PERSIST_BACKEND is 'hf-xet'. Set PERSIST_BACKEND='gdrive-mount', 'gdrive-rclone', or 'gcs' in config.env first."
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]] || [[ ! -f "${MODEL_DIR}/.download_complete" ]]; then
  log "ERROR: Missing ${VENV_DIR} or completed model at ${MODEL_DIR}. Run './colabctl.sh up' first."
  exit 1
fi

# Pack venv only if not already cached remotely (or force via FORCE_VENV_SNAPSHOT=1)
PACK_VENV=1
if [[ "${FORCE_VENV_SNAPSHOT:-0}" != "1" ]]; then
  if [[ "$PERSIST_BACKEND" == "gdrive-mount" && -f "${GDRIVE_MOUNT_DIR}/env/vllm-g4.tar.zst" ]]; then
    PACK_VENV=0
  elif [[ "$PERSIST_BACKEND" == "gcs" && -n "$GCS_BUCKET" ]] && gcloud storage ls "${GCS_BUCKET}/env/vllm-g4.tar.zst" >/dev/null 2>&1; then
    PACK_VENV=0
  elif [[ "$PERSIST_BACKEND" == "gdrive-rclone" && -n "$RCLONE_REMOTE" && -f /tmp/rclone.conf ]] && rclone --config /tmp/rclone.conf lsf "${RCLONE_REMOTE}/env/vllm-g4.tar.zst" 2>/dev/null | grep -q "vllm-g4.tar.zst"; then
    PACK_VENV=0
  fi
fi

if [[ "$PACK_VENV" -eq 1 ]]; then
  log "Packing ${VENV_DIR} with zstd (multi-threaded)..."
  tar --zstd -cf /tmp/vllm-g4.tar.zst -C /content venv
  log "Packed venv size: $(du -sh /tmp/vllm-g4.tar.zst | awk '{print $1}')"
else
  log "Remote vllm-g4.tar.zst already exists, skipping venv repack (set FORCE_VENV_SNAPSHOT=1 to overwrite)."
fi

JIT_ARCHIVE=""
if [[ -d "$HOME/.cache/flashinfer" || -d "$HOME/.cache/vllm" ]]; then
  JIT_DIRS=()
  [[ -d "$HOME/.cache/flashinfer" ]] && JIT_DIRS+=(flashinfer)
  [[ -d "$HOME/.cache/vllm" ]] && JIT_DIRS+=(vllm)
  if (( ${#JIT_DIRS[@]} > 0 )); then
    log "Packing ${SM_TAG} JIT cache (${JIT_DIRS[*]}) -> ${JIT_FILE}..."
    tar --zstd -cf "/tmp/${JIT_FILE}" -C "$HOME/.cache" "${JIT_DIRS[@]}"
    JIT_ARCHIVE="/tmp/${JIT_FILE}"
    log "Packed JIT cache size: $(du -sh "${JIT_ARCHIVE}" | awk '{print $1}')"
  fi
fi

if [[ "$PERSIST_BACKEND" == "gcs" ]]; then
  [[ -n "$GCS_BUCKET" ]] || { log "ERROR: GCS_BUCKET is empty."; exit 1; }
  if [[ -f /tmp/gcs-sa.json ]]; then
    gcloud auth activate-service-account --key-file=/tmp/gcs-sa.json --quiet
  fi
  if [[ "$PACK_VENV" -eq 1 ]]; then
    log "Uploading venv archive to ${GCS_BUCKET}/env/vllm-g4.tar.zst..."
    gcloud storage cp /tmp/vllm-g4.tar.zst "${GCS_BUCKET}/env/vllm-g4.tar.zst"
  fi
  if [[ -n "${JIT_ARCHIVE}" && -f "${JIT_ARCHIVE}" ]]; then
    log "Uploading ${SM_TAG} JIT cache to ${GCS_BUCKET}/env/${JIT_FILE}..."
    gcloud storage cp "${JIT_ARCHIVE}" "${GCS_BUCKET}/env/${JIT_FILE}"
  fi
  log "Syncing weights to ${GCS_BUCKET}/models/${MODEL_DIR_NAME}/..."
  gcloud storage rsync -r "${MODEL_DIR}" "${GCS_BUCKET}/models/${MODEL_DIR_NAME}"
elif [[ "$PERSIST_BACKEND" == "gdrive-rclone" ]]; then
  [[ -n "$RCLONE_REMOTE" && -f /tmp/rclone.conf ]] || { log "ERROR: RCLONE_REMOTE or /tmp/rclone.conf missing."; exit 1; }
  if [[ "$PACK_VENV" -eq 1 ]]; then
    log "Uploading venv archive to ${RCLONE_REMOTE}/env/vllm-g4.tar.zst..."
    rclone --config /tmp/rclone.conf copyto --multi-thread-streams=8 \
      /tmp/vllm-g4.tar.zst "${RCLONE_REMOTE}/env/vllm-g4.tar.zst"
  fi
  if [[ -n "${JIT_ARCHIVE}" && -f "${JIT_ARCHIVE}" ]]; then
    log "Uploading ${SM_TAG} JIT cache to ${RCLONE_REMOTE}/env/${JIT_FILE}..."
    rclone --config /tmp/rclone.conf copyto --multi-thread-streams=8 \
      "${JIT_ARCHIVE}" "${RCLONE_REMOTE}/env/${JIT_FILE}"
  fi
  log "Syncing weights to ${RCLONE_REMOTE}/models/${MODEL_DIR_NAME}/..."
  rclone --config /tmp/rclone.conf copy --transfers=8 --multi-thread-streams=8 --stats=15s \
    "${MODEL_DIR}" "${RCLONE_REMOTE}/models/${MODEL_DIR_NAME}"
elif [[ "$PERSIST_BACKEND" == "gdrive-mount" ]]; then
  [[ -d "$(dirname "$GDRIVE_MOUNT_DIR")" ]] || { log "ERROR: Google Drive is not mounted at $(dirname "$GDRIVE_MOUNT_DIR")."; exit 1; }
  mkdir -p "${GDRIVE_MOUNT_DIR}/env" "${GDRIVE_MOUNT_DIR}/models/${MODEL_DIR_NAME}"
  if [[ "$PACK_VENV" -eq 1 ]]; then
    log "Copying venv archive to ${GDRIVE_MOUNT_DIR}/env/vllm-g4.tar.zst..."
    cp /tmp/vllm-g4.tar.zst "${GDRIVE_MOUNT_DIR}/env/vllm-g4.tar.zst"
  fi
  if [[ -n "${JIT_ARCHIVE}" && -f "${JIT_ARCHIVE}" ]]; then
    log "Copying ${SM_TAG} JIT cache to ${GDRIVE_MOUNT_DIR}/env/${JIT_FILE}..."
    cp "${JIT_ARCHIVE}" "${GDRIVE_MOUNT_DIR}/env/${JIT_FILE}"
  fi
  log "Syncing clean symlink-free weights to ${GDRIVE_MOUNT_DIR}/models/${MODEL_DIR_NAME}/..."
  rsync -ah --exclude='.download_complete' --info=progress2 "${MODEL_DIR}/" "${GDRIVE_MOUNT_DIR}/models/${MODEL_DIR_NAME}/"
  touch "${GDRIVE_MOUNT_DIR}/models/${MODEL_DIR_NAME}/.download_complete"
else
  log "ERROR: Unsupported PERSIST_BACKEND=${PERSIST_BACKEND}"
  exit 1
fi

rm -f /tmp/vllm-g4.tar.zst "/tmp/${JIT_FILE}"
log "Snapshot (${SM_TAG}) complete! Future G4/A100/H100 boots will restore directly from ${PERSIST_BACKEND}."
