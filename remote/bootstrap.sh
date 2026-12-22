#!/usr/bin/env bash
set -euo pipefail

# Remote bootstrap script for Colab G4 (96GB SM 12.0) / A100 (80GB SM 8.0) / H100 (80GB SM 9.0)
ENV_FILE="/tmp/qwen4_remote.env"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-auto}"
MTP_TOKENS="${MTP_TOKENS:-3}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-auto}"
REMOTE_PORT="${REMOTE_PORT:-8000}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
VLLM_API_KEY="${VLLM_API_KEY:-}"
ENABLE_CLOUDFLARED="${ENABLE_CLOUDFLARED:-0}"
ALLOW_UNAUTHENTICATED_TUNNEL="${ALLOW_UNAUTHENTICATED_TUNNEL:-0}"
CLOUDFLARE_TUNNEL_TOKEN="${CLOUDFLARE_TUNNEL_TOKEN:-}"
CLOUDFLARE_PUBLIC_URL="${CLOUDFLARE_PUBLIC_URL:-}"
CLOUDFLARE_PUBLIC_URL="${CLOUDFLARE_PUBLIC_URL%/}"
PERSIST_BACKEND="${PERSIST_BACKEND:-gdrive-mount}"
AUTO_SNAPSHOT_ON_FIRST_RUN="${AUTO_SNAPSHOT_ON_FIRST_RUN:-1}"
GCS_BUCKET="${GCS_BUCKET:-}"
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive:qwen4}"
GDRIVE_MOUNT_DIR="${GDRIVE_MOUNT_DIR:-/content/drive/MyDrive/qwen4}"
HF_TOKEN="${HF_TOKEN:-}"

MODEL_DIR_NAME="$(echo "$MODEL_ID" | tr '/' '_')"
VENV_DIR="/content/venv"
MODEL_DIR="/content/models/${MODEL_DIR_NAME}"
LOG_FILE="/tmp/vllm.log"
PID_FILE="/tmp/vllm.pid"
NEEDS_SNAPSHOT=0

export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export DEBIAN_FRONTEND=noninteractive
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export VLLM_USE_RUST_FRONTEND=1
if [[ -n "$HF_TOKEN" ]]; then
  export HF_TOKEN
fi

log() {
  echo "[bootstrap $(date '+%H:%M:%S')] $*"
}

# 0. Fast-path: if already serving and healthy, ensure cloudflared (if enabled) and exit
ensure_cloudflared() {
  if [[ "${ENABLE_CLOUDFLARED}" != "1" ]]; then
    return 0
  fi
  if [[ -z "${VLLM_API_KEY}" && "${ALLOW_UNAUTHENTICATED_TUNNEL}" != "1" ]]; then
    log "ERROR: Refusing to start Cloudflare Tunnel (ENABLE_CLOUDFLARED=1) with empty VLLM_API_KEY."
    log "       Set a strong VLLM_API_KEY in config.env, or set ALLOW_UNAUTHENTICATED_TUNNEL=1 if protected externally (e.g. Cloudflare Access)."
    exit 1
  fi
  if ! command -v cloudflared >/dev/null 2>&1; then
    curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
    chmod +x /usr/local/bin/cloudflared
  fi

  # Mode A: Cloudflare Named Tunnel (fixed custom domain via TUNNEL_TOKEN env var, hidden from ps)
  if [[ -n "${CLOUDFLARE_TUNNEL_TOKEN}" ]]; then
    if pgrep -x cloudflared >/dev/null 2>&1 && [[ "$(cat /tmp/cloudflared.mode 2>/dev/null || true)" == "named" ]]; then
      log "Cloudflare Named Tunnel already running (${CLOUDFLARE_PUBLIC_URL:-configured custom domain})."
      return 0
    fi
    pkill -x cloudflared 2>/dev/null || true
    sleep 1
    rm -f /tmp/cloudflared.log
    TUNNEL_TOKEN="${CLOUDFLARE_TUNNEL_TOKEN}" \
      nohup cloudflared tunnel --no-autoupdate --protocol http2 --logfile /tmp/cloudflared.log run >/dev/null 2>&1 </dev/null &
    sleep 5
    if pgrep -x cloudflared >/dev/null 2>&1; then
      echo "named" > /tmp/cloudflared.mode
      if [[ -n "${CLOUDFLARE_PUBLIC_URL}" ]]; then
        log "Cloudflare Named Tunnel READY: ${CLOUDFLARE_PUBLIC_URL}/v1"
      else
        log "Cloudflare Named Tunnel READY (check Cloudflare Zero Trust dashboard for your fixed hostname)."
      fi
    else
      log "WARNING: Cloudflare Named Tunnel exited early! Recent log:"
      tail -n 15 /tmp/cloudflared.log 2>/dev/null || true
    fi
    return 0
  fi

  # Mode B: Fallback to ephemeral Quick Tunnel (trycloudflare.com)
  if pgrep -x cloudflared >/dev/null 2>&1 && [[ -f /tmp/cloudflared.log ]] && [[ "$(cat /tmp/cloudflared.mode 2>/dev/null || echo quick)" == "quick" ]]; then
    local existing_url
    existing_url="$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' /tmp/cloudflared.log | head -n 1 || true)"
    if [[ -n "$existing_url" ]]; then
      log "Cloudflare public endpoint (existing): ${existing_url}/v1"
      return 0
    fi
  fi

  local try
  for try in 1 2; do
    pkill -x cloudflared 2>/dev/null || true
    sleep 1
    rm -f /tmp/cloudflared.log
    nohup cloudflared tunnel --no-autoupdate --protocol http2 --url "http://127.0.0.1:${REMOTE_PORT}" --logfile /tmp/cloudflared.log >/dev/null 2>&1 </dev/null &
    sleep 7
    local cf_url
    cf_url="$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' /tmp/cloudflared.log | head -n 1 || true)"
    if [[ -n "$cf_url" ]]; then
      echo "quick" > /tmp/cloudflared.mode
      log "Cloudflare public endpoint (attempt ${try}): ${cf_url}"
      for _ in 1 2 3 4; do
        if curl -sf --max-time 6 "${cf_url}/health" >/dev/null 2>&1; then
          log "Cloudflare endpoint verified OK: ${cf_url}/v1"
          return 0
        fi
        sleep 3
      done
    fi
    log "Cloudflare quick tunnel DNS not ready yet on attempt ${try}; retrying..."
  done
  log "Cloudflare tunnel started (check /tmp/cloudflared.log for URL)."
}

if curl -sf "http://127.0.0.1:${REMOTE_PORT}/health" >/dev/null 2>&1; then
  log "vLLM server is already running and healthy on port ${REMOTE_PORT}."
  ensure_cloudflared
  exit 0
fi

# 0.5 Hardware probe & G4 (SM 12.0) / H100 (SM 9.0) / A100 (SM 8.0) auto-tuning
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || echo unknown)"
GPU_MEM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 || echo 0)"
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 || echo 0.0)"
GPU_CC_MAJOR="${GPU_CC%%.*}"
GPU_CC_MINOR="${GPU_CC#*.}"
GPU_CC_NUM="$(( ${GPU_CC_MAJOR:-0} * 10 + ${GPU_CC_MINOR:-0} ))"
SM_TAG="sm${GPU_CC_NUM}"

log "Detected GPU: ${GPU_NAME} | VRAM=${GPU_MEM_MIB} MiB | SM=${GPU_CC} (${SM_TAG})"

# Hard guard: prevent silently OOMing on <70GB GPUs (e.g. L4 24GB or A100 40GB) with 60GB FP8 checkpoint
if [[ "${GPU_MEM_MIB:-0}" -gt 0 && "${GPU_MEM_MIB}" -lt 70000 && "${MODEL_ID}" == *"FP8"* ]]; then
  log "ERROR: ${GPU_NAME} only has ${GPU_MEM_MIB} MiB VRAM (< 70GB). ${MODEL_ID} with 1M context requires G4 (96GB), A100-80GB, or H100-80GB."
  exit 1
fi

# Resolve adaptive KV cache & indexer precision by SM architecture
if [[ "${KV_CACHE_DTYPE}" == "auto" ]]; then
  KV_CACHE_DTYPE="fp8"
fi
if [[ "${GPU_CC_NUM}" -gt 0 && "${GPU_CC_NUM}" -lt 89 && "${KV_CACHE_DTYPE}" == "nvfp4" ]]; then
  log "GPU SM ${GPU_CC} (< 8.9) does not support native NVFP4 KV kernels; overriding KV_CACHE_DTYPE=fp8."
  KV_CACHE_DTYPE="fp8"
fi

if [[ "${INDEXER_KV_DTYPE}" == "auto" ]]; then
  if [[ "${GPU_CC_NUM}" -ge 89 ]]; then
    # Blackwell (G4 SM 12.0) & Hopper (H100 SM 9.0): native FP8 QSA indexer
    INDEXER_KV_DTYPE="fp8"
  else
    # Ampere (A100 SM 8.0): QSA indexer requires bf16/auto
    INDEXER_KV_DTYPE="auto"
  fi
elif [[ "${GPU_CC_NUM}" -gt 0 && "${GPU_CC_NUM}" -lt 89 && "${INDEXER_KV_DTYPE}" == "fp8" ]]; then
  log "GPU SM ${GPU_CC} (< 8.9) does not support fp8 QSA indexer; overriding INDEXER_KV_DTYPE=auto."
  INDEXER_KV_DTYPE="auto"
fi

if [[ "${GPU_MEM_UTIL}" == "auto" ]]; then
  if [[ "${GPU_MEM_MIB:-0}" -ge 90000 ]]; then
    # G4 96GB GDDR7
    GPU_MEM_UTIL="0.92"
  else
    # A100 80GB / H100 80GB
    GPU_MEM_UTIL="0.90"
  fi
fi

log "Resolved runtime profile [${SM_TAG}]: kv=${KV_CACHE_DTYPE}, indexer=${INDEXER_KV_DTYPE}, gpu_mem_util=${GPU_MEM_UTIL}, mtp=${MTP_TOKENS}, max_len=${MAX_MODEL_LEN}"

mkdir -p /content/models

# 1. Ensure lightweight system utilities
ensure_base_tools() {
  if ! command -v zstd >/dev/null 2>&1 || ! command -v rsync >/dev/null 2>&1; then
    log "Installing zstd & rsync..."
    apt-get update -qq && apt-get install -y -qq zstd rsync >/dev/null
  fi
  if ! command -v uv >/dev/null 2>&1; then
    log "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    export PATH="$HOME/.local/bin:$PATH"
  fi
  if [[ "$PERSIST_BACKEND" == "gdrive-rclone" ]] && [[ -f /tmp/rclone.conf ]] && ! command -v rclone >/dev/null 2>&1; then
    log "Installing rclone..."
    curl -s https://rclone.org/install.sh | bash >/dev/null 2>&1
  fi
  if [[ "$PERSIST_BACKEND" == "gcs" && -f /tmp/gcs-sa.json ]]; then
    gcloud auth activate-service-account --key-file=/tmp/gcs-sa.json --quiet
  fi
}

ensure_base_tools

# 2. Restore or install vLLM virtual environment + SM-specific JIT cache
restore_jit_cache() {
  local jit_file="jit-cache-${SM_TAG}.tar.zst"
  local restored_jit=0
  mkdir -p "$HOME/.cache"

  if [[ "$PERSIST_BACKEND" == "gcs" && -n "$GCS_BUCKET" ]]; then
    if gcloud storage ls "${GCS_BUCKET}/env/${jit_file}" >/dev/null 2>&1; then
      log "Restoring ${SM_TAG} JIT cache from ${GCS_BUCKET}/env/${jit_file}..."
      gcloud storage cp "${GCS_BUCKET}/env/${jit_file}" "/tmp/${jit_file}"
      tar --zstd -xf "/tmp/${jit_file}" -C "$HOME/.cache"
      rm -f "/tmp/${jit_file}"
      restored_jit=1
    fi
  elif [[ "$PERSIST_BACKEND" == "gdrive-rclone" && -n "$RCLONE_REMOTE" && -f /tmp/rclone.conf ]]; then
    if rclone --config /tmp/rclone.conf lsf "${RCLONE_REMOTE}/env/${jit_file}" 2>/dev/null | grep -q "${jit_file}"; then
      log "Restoring ${SM_TAG} JIT cache from Drive (${RCLONE_REMOTE}/env/${jit_file})..."
      rclone --config /tmp/rclone.conf copyto --multi-thread-streams=8 \
        "${RCLONE_REMOTE}/env/${jit_file}" "/tmp/${jit_file}"
      tar --zstd -xf "/tmp/${jit_file}" -C "$HOME/.cache"
      rm -f "/tmp/${jit_file}"
      restored_jit=1
    fi
  elif [[ "$PERSIST_BACKEND" == "gdrive-mount" ]]; then
    if [[ -f "${GDRIVE_MOUNT_DIR}/env/${jit_file}" ]]; then
      log "Restoring ${SM_TAG} JIT cache from mounted Drive (${jit_file})..."
      tar --zstd -xf "${GDRIVE_MOUNT_DIR}/env/${jit_file}" -C "$HOME/.cache"
      restored_jit=1
    elif [[ "${SM_TAG}" == "sm80" && -f "${GDRIVE_MOUNT_DIR}/env/jit-cache.tar.zst" ]]; then
      log "Restoring legacy sm80 JIT cache from mounted Drive (jit-cache.tar.zst)..."
      tar --zstd -xf "${GDRIVE_MOUNT_DIR}/env/jit-cache.tar.zst" -C "$HOME/.cache"
      restored_jit=1
    fi
  fi

  if [[ "$restored_jit" -eq 0 ]]; then
    log "No prebuilt JIT cache for ${SM_TAG} yet; first launch will compile kernels and snapshot ${jit_file}."
    NEEDS_SNAPSHOT=1
  fi
}

restore_or_install_venv() {
  if [[ -x "${VENV_DIR}/bin/vllm" ]] && "${VENV_DIR}/bin/python" -c "import vllm, torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    log "Existing healthy vLLM venv found at ${VENV_DIR}, skipping install."
    restore_jit_cache
    return 0
  fi

  local restored=0
  if [[ "$PERSIST_BACKEND" == "gcs" && -n "$GCS_BUCKET" ]]; then
    if gcloud storage ls "${GCS_BUCKET}/env/vllm-g4.tar.zst" >/dev/null 2>&1; then
      log "Restoring prebuilt vLLM venv from ${GCS_BUCKET}/env/vllm-g4.tar.zst..."
      gcloud storage cp "${GCS_BUCKET}/env/vllm-g4.tar.zst" /tmp/vllm-g4.tar.zst
      tar --zstd -xf /tmp/vllm-g4.tar.zst -C /content
      rm -f /tmp/vllm-g4.tar.zst
      restored=1
    fi
  elif [[ "$PERSIST_BACKEND" == "gdrive-rclone" && -n "$RCLONE_REMOTE" && -f /tmp/rclone.conf ]]; then
    if rclone --config /tmp/rclone.conf lsf "${RCLONE_REMOTE}/env/vllm-g4.tar.zst" 2>/dev/null | grep -q "vllm-g4.tar.zst"; then
      log "Restoring prebuilt vLLM venv from Google Drive (${RCLONE_REMOTE}/env/vllm-g4.tar.zst)..."
      rclone --config /tmp/rclone.conf copyto --multi-thread-streams=8 \
        "${RCLONE_REMOTE}/env/vllm-g4.tar.zst" /tmp/vllm-g4.tar.zst
      tar --zstd -xf /tmp/vllm-g4.tar.zst -C /content
      rm -f /tmp/vllm-g4.tar.zst
      restored=1
    fi
  elif [[ "$PERSIST_BACKEND" == "gdrive-mount" && -f "${GDRIVE_MOUNT_DIR}/env/vllm-g4.tar.zst" ]]; then
    log "Restoring prebuilt vLLM venv from mounted Drive (${GDRIVE_MOUNT_DIR}/env/vllm-g4.tar.zst)..."
    tar --zstd -xf "${GDRIVE_MOUNT_DIR}/env/vllm-g4.tar.zst" -C /content
    restored=1
  fi

  if [[ "$restored" -eq 1 ]]; then
    if ! "${VENV_DIR}/bin/python" -c "import vllm, torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      log "Restored venv is incompatible with current Colab Python/CUDA; rebuilding cleanly via uv..."
      rm -rf "${VENV_DIR}"
      restored=0
    fi
  fi

  if [[ "$restored" -eq 0 ]]; then
    log "Creating Python venv at ${VENV_DIR} and installing vLLM nightly (--prerelease=allow) + hf_xet via uv..."
    uv venv --seed "$VENV_DIR"
    uv pip install --python "${VENV_DIR}/bin/python" \
      --prerelease=allow \
      vllm huggingface_hub hf_xet transformers accelerate \
      --torch-backend=auto \
      --extra-index-url https://wheels.vllm.ai/nightly
    NEEDS_SNAPSHOT=1
  fi

  restore_jit_cache
  log "vLLM version: $("${VENV_DIR}/bin/python" -c 'import vllm; print(vllm.__version__)')"
}

restore_or_install_venv

# 3. Restore or download clean symlink-free model weights onto fast local NVMe SSD
restore_or_download_model() {
  if [[ -f "${MODEL_DIR}/.download_complete" ]]; then
    log "Model weights already ready on local SSD at ${MODEL_DIR}, skipping download."
    return 0
  fi

  mkdir -p "$MODEL_DIR"
  local restored=0
  if [[ "$PERSIST_BACKEND" == "gcs" && -n "$GCS_BUCKET" ]]; then
    if gcloud storage ls "${GCS_BUCKET}/models/${MODEL_DIR_NAME}/.download_complete" >/dev/null 2>&1; then
      log "Restoring weights from ${GCS_BUCKET}/models/${MODEL_DIR_NAME} (GCP internal network)..."
      gcloud storage cp -r "${GCS_BUCKET}/models/${MODEL_DIR_NAME}/*" "${MODEL_DIR}/"
      touch "${MODEL_DIR}/.download_complete"
      restored=1
    fi
  elif [[ "$PERSIST_BACKEND" == "gdrive-rclone" && -n "$RCLONE_REMOTE" && -f /tmp/rclone.conf ]]; then
    if rclone --config /tmp/rclone.conf lsf "${RCLONE_REMOTE}/models/${MODEL_DIR_NAME}/.download_complete" 2>/dev/null | grep -q ".download_complete"; then
      log "Restoring weights from Google Drive (${RCLONE_REMOTE}/models/${MODEL_DIR_NAME}) -> local SSD..."
      rclone --config /tmp/rclone.conf copy --transfers=8 --multi-thread-streams=8 --stats=15s \
        "${RCLONE_REMOTE}/models/${MODEL_DIR_NAME}" "${MODEL_DIR}"
      touch "${MODEL_DIR}/.download_complete"
      restored=1
    fi
  elif [[ "$PERSIST_BACKEND" == "gdrive-mount" && -f "${GDRIVE_MOUNT_DIR}/models/${MODEL_DIR_NAME}/.download_complete" ]]; then
    log "Copying clean symlink-free weights from mounted Drive (${GDRIVE_MOUNT_DIR}/models/${MODEL_DIR_NAME}) -> local SSD (parallel 8x)..."
    local src_dir="${GDRIVE_MOUNT_DIR}/models/${MODEL_DIR_NAME}"
    # Sync directory skeleton & small files first, excluding .download_complete and large shards
    rsync -ah --exclude='.download_complete' --exclude='*.safetensors' "${src_dir}/" "${MODEL_DIR}/"
    # Parallel 8x copy large safetensors shards (preserve mtime with cp -pf so rsync never re-copies!)
    find "${src_dir}" -maxdepth 1 -type f -name '*.safetensors' -print0 \
      | xargs -0 -P 8 -I {} bash -c '
          src="$1"; dst_dir="$2"; base="$(basename "$src")"
          src_sz="$(stat -c%s "$src")"
          if [[ -f "${dst_dir}/${base}" && "$(stat -c%s "${dst_dir}/${base}")" == "${src_sz}" ]]; then
            echo "[bootstrap] [skip] ${base} (already complete)"
            exit 0
          fi
          cp -pf "$src" "${dst_dir}/${base}.part" && mv -f "${dst_dir}/${base}.part" "${dst_dir}/${base}"
          echo "[bootstrap] [done] ${base} ($(( src_sz / 1048576 )) MiB)"
        ' _ {} "${MODEL_DIR}"
    # Final verification pass using --size-only so completed shards are never re-copied due to mtime skew
    rsync -ah --size-only --exclude='.download_complete' "${src_dir}/" "${MODEL_DIR}/"
    touch "${MODEL_DIR}/.download_complete"
    restored=1
  fi

  if [[ "$restored" -eq 0 ]]; then
    log "No cached snapshot found in ${PERSIST_BACKEND}; downloading ${MODEL_ID} via HF Xet (HF_XET_HIGH_PERFORMANCE=1)..."
    MODEL_ID="${MODEL_ID}" MODEL_DIR="${MODEL_DIR}" "${VENV_DIR}/bin/python" - <<'PY'
import os, time
from huggingface_hub import snapshot_download
t0 = time.time()
snapshot_download(
    repo_id=os.environ["MODEL_ID"],
    local_dir=os.environ["MODEL_DIR"],
    token=os.environ.get("HF_TOKEN") or None,
)
print(f"[bootstrap] Download finished in {time.time() - t0:.1f}s")
PY
    touch "${MODEL_DIR}/.download_complete"
    NEEDS_SNAPSHOT=1
  fi
  log "Model disk usage on local SSD: $(du -sh "${MODEL_DIR}" | awk '{print $1}')"
}

restore_or_download_model

# 4. Launch vLLM server in background
if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    log "Stopping unhealthy/stale vLLM process PID=${OLD_PID}..."
    kill "$OLD_PID" 2>/dev/null || true
    sleep 2
  fi
fi

CMD=(
  "${VENV_DIR}/bin/vllm" serve "${MODEL_DIR}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host 127.0.0.1
  --port "${REMOTE_PORT}"
  --tensor-parallel-size 1
  --trust-remote-code
  --enable-prefix-caching
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
  --disable-flashinfer-autotune
  --kv-cache-dtype "${KV_CACHE_DTYPE}"
  --attention-config.indexer_kv_dtype "${INDEXER_KV_DTYPE}"
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
)

if [[ "${MTP_TOKENS}" -gt 0 ]]; then
  CMD+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS},\"index_share_for_mtp_iteration\":true}")
fi

if [[ -n "${VLLM_API_KEY}" ]]; then
  CMD+=(--api-key "${VLLM_API_KEY}")
fi

if [[ -n "${VLLM_EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${VLLM_EXTRA_ARGS})
  CMD+=("${EXTRA_ARR[@]}")
fi

SAFE_CMD=()
REDACT_NEXT=0
for arg in "${CMD[@]}"; do
  if [[ "${REDACT_NEXT}" -eq 1 ]]; then
    SAFE_CMD+=("<REDACTED>")
    REDACT_NEXT=0
  elif [[ "${arg}" == "--api-key" ]]; then
    SAFE_CMD+=("${arg}")
    REDACT_NEXT=1
  elif [[ "${arg}" == --api-key=* ]]; then
    SAFE_CMD+=("--api-key=<REDACTED>")
  else
    SAFE_CMD+=("${arg}")
  fi
done

log "Starting vLLM server: ${SAFE_CMD[*]}"
nohup "${CMD[@]}" >"${LOG_FILE}" 2>&1 </dev/null &
VLLM_PID=$!
echo "$VLLM_PID" > "$PID_FILE"
log "vLLM launched with PID=${VLLM_PID}. Waiting for /health..."

# 5. Wait for readiness (up to 15 minutes for first JIT compilation & CUDA graph capture)
READY=0
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${REMOTE_PORT}/health" >/dev/null 2>&1; then
    READY=1
    log "vLLM server is READY on 127.0.0.1:${REMOTE_PORT}!"
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    log "ERROR: vLLM process exited unexpectedly! Last 50 log lines:"
    tail -n 50 "${LOG_FILE}" || true
    exit 1
  fi
  if (( i % 3 == 0 )); then
    LAST_LINE="$(tail -n 1 "${LOG_FILE}" 2>/dev/null || true)"
    log "Still loading ($((i * 5))s)... ${LAST_LINE}"
  fi
  sleep 5
done

if [[ "$READY" -ne 1 ]]; then
  log "ERROR: Timed out waiting for vLLM /health. Last 50 log lines:"
  tail -n 50 "${LOG_FILE}" || true
  exit 1
fi

# 6. Cloudflare Tunnel (Named Tunnel or HTTP/2 Quick Tunnel fallback)
ensure_cloudflared

# 7. Auto-snapshot in background (venv + SM-specific JIT cache + weights) if anything was newly built/downloaded
if [[ "${NEEDS_SNAPSHOT}" -eq 1 && "${AUTO_SNAPSHOT_ON_FIRST_RUN}" == "1" && -x /tmp/snapshot.sh ]]; then
  if [[ "$PERSIST_BACKEND" == "gcs" && -n "$GCS_BUCKET" ]] || \
     [[ "$PERSIST_BACKEND" == "gdrive-rclone" && -n "$RCLONE_REMOTE" && -f /tmp/rclone.conf ]] || \
     [[ "$PERSIST_BACKEND" == "gdrive-mount" && -d "$(dirname "$GDRIVE_MOUNT_DIR")" ]]; then
    log "Starting background snapshot (${SM_TAG}) to ${PERSIST_BACKEND} (log: /tmp/snapshot.log)..."
    nohup bash /tmp/snapshot.sh >/tmp/snapshot.log 2>&1 </dev/null &
  else
    log "Skipping auto-snapshot: ${PERSIST_BACKEND} not ready."
  fi
fi
