#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${ROOT_DIR}/.state"
CONFIG_FILE="${ROOT_DIR}/config.env"
EXAMPLE_CONFIG="${ROOT_DIR}/config.env.example"

mkdir -p "${STATE_DIR}"

if [[ ! -f "${CONFIG_FILE}" ]]; then
  if [[ -f "${EXAMPLE_CONFIG}" ]]; then
    cp "${EXAMPLE_CONFIG}" "${CONFIG_FILE}"
  else
    echo "[colabctl] ERROR: Missing config.env and config.env.example" >&2
    exit 1
  fi
fi

# shellcheck disable=SC1090
source "${CONFIG_FILE}"

SESSION_NAME="${SESSION_NAME:-qwen4-g4}"
GPU_FALLBACK_ORDER="${GPU_FALLBACK_ORDER:-G4:std,A100:hm,H100:std}"
COLAB_REQUEST_TIMEOUT="${COLAB_REQUEST_TIMEOUT:-90}"
COLAB_ASSIGN_RETRIES="${COLAB_ASSIGN_RETRIES:-1}"
MAX_WAIT_ATTEMPTS="${MAX_WAIT_ATTEMPTS:-8}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-auto}"
MTP_TOKENS="${MTP_TOKENS:-3}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-auto}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
VLLM_API_KEY="${VLLM_API_KEY:-}"
REMOTE_PORT="${REMOTE_PORT:-8000}"
LOCAL_PORT="${LOCAL_PORT:-8000}"
SSH_KEY_PATH="${SSH_KEY_PATH:-$HOME/.ssh/id_ed25519}"
ENABLE_CLOUDFLARED="${ENABLE_CLOUDFLARED:-1}"
CLOUDFLARE_TUNNEL_TOKEN="${CLOUDFLARE_TUNNEL_TOKEN:-}"
CLOUDFLARE_PUBLIC_URL="${CLOUDFLARE_PUBLIC_URL%/}"
IDLE_TIMEOUT_MIN="${IDLE_TIMEOUT_MIN:-60}"
MAX_UPTIME_HOURS="${MAX_UPTIME_HOURS:-8}"
KEEPALIVE_INTERVAL_MIN="${KEEPALIVE_INTERVAL_MIN:-10}"
WATCHDOG_INTERVAL_SEC="${WATCHDOG_INTERVAL_SEC:-30}"
ALLOW_REBUILD_ATTACHED="${ALLOW_REBUILD_ATTACHED:-0}"
PERSIST_BACKEND="${PERSIST_BACKEND:-gdrive-mount}"
AUTO_SNAPSHOT_ON_FIRST_RUN="${AUTO_SNAPSHOT_ON_FIRST_RUN:-1}"
GDRIVE_MOUNT_DIR="${GDRIVE_MOUNT_DIR:-/content/drive/MyDrive/qwen4}"
GCS_BUCKET="${GCS_BUCKET:-}"
GCS_SA_KEY="${GCS_SA_KEY:-}"
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive:qwen4}"
RCLONE_CONF="${RCLONE_CONF:-$HOME/.config/rclone/rclone.conf}"
HF_TOKEN="${HF_TOKEN:-}"

COLAB_PY="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
TUNNEL_PID_FILE="${STATE_DIR}/tunnel.pid"
TUNNEL_LOG_FILE="${STATE_DIR}/tunnel.log"
SSH_MUX_SOCK="${STATE_DIR}/ssh_mux.sock"
WATCHDOG_PID_FILE="${STATE_DIR}/watchdog.pid"
WATCHDOG_LOG_FILE="${STATE_DIR}/watchdog.log"
ENDPOINT_FILE="${STATE_DIR}/endpoint"
OWNERSHIP_FILE="${STATE_DIR}/ownership"
STARTED_AT_FILE="${STATE_DIR}/started_at"
LAST_ACTIVE_FILE="${STATE_DIR}/last_active_at"
LAST_TOKENS_FILE="${STATE_DIR}/last_tokens"
LAST_KEEPALIVE_FILE="${STATE_DIR}/last_keepalive_at"

export PATH="$HOME/.local/bin:$PATH"

log() {
  echo "[colabctl $(date '+%H:%M:%S')] $*"
}

die() {
  echo "[colabctl] ERROR: $*" >&2
  exit 1
}

require_prereqs() {
  command -v colab >/dev/null 2>&1 || die "'colab' CLI not found in PATH."
  command -v ssh >/dev/null 2>&1 || die "'ssh' not found."
  command -v curl >/dev/null 2>&1 || die "'curl' not found."
  [[ -x "${COLAB_PY}" ]] || die "colab-cli python not found at ${COLAB_PY}"
  if [[ ! -f "${SSH_KEY_PATH}" ]]; then
    die "SSH key not found at ${SSH_KEY_PATH}. Run: ssh-keygen -t ed25519 -f ${SSH_KEY_PATH}"
  fi
}

# Read local session endpoint from colab-cli StateStore
get_local_session_endpoint() {
  "${COLAB_PY}" - "${SESSION_NAME}" <<'PY' 2>/dev/null || true
import sys
from colab_cli.common import state
s = state.store.get(sys.argv[1])
if s and s.endpoint:
    print(s.endpoint)
PY
}

# 3-state remote session check: PRESENT | ABSENT | UNKNOWN
# Redirects stdout inside colab-cli calls so OAuth interactive prompts can NEVER pollute the state token!
check_remote_session_state() {
  local expected_ep=""
  if [[ -f "${ENDPOINT_FILE}" ]]; then
    expected_ep="$(cat "${ENDPOINT_FILE}" 2>/dev/null || true)"
  fi
  local raw
  raw="$("${COLAB_PY}" - "${SESSION_NAME}" "${expected_ep}" <<'PY' 2>/dev/null || true
import contextlib, sys
from colab_cli.common import state

sess_name = sys.argv[1]
expected_ep = sys.argv[2].strip()

try:
    with contextlib.redirect_stdout(sys.stderr):
        assignments = state.client.list_assignments()
except BaseException:
    print("STATE=UNKNOWN")
    sys.exit(0)

local_s = state.store.get(sess_name)
target_ep = expected_ep or (local_s.endpoint if local_s else "")

if not target_ep:
    print("STATE=ABSENT")
    sys.exit(0)

match = next((a for a in assignments if a.endpoint == target_ep), None)
if match is None:
    print("STATE=ABSENT")
    sys.exit(0)

# Refresh local session token/url while preserving kernel_id & session_id
if local_s is not None and local_s.endpoint == match.endpoint:
    local_s.token = match.runtime_proxy_info.token
    local_s.url = match.runtime_proxy_info.url
    local_s.token_expires_at = match.runtime_proxy_info.expires_at()
    state.store.add(local_s)

print("STATE=PRESENT")
PY
)"
  case "${raw}" in
    *"STATE=PRESENT"*) echo "PRESENT" ;;
    *"STATE=ABSENT"*)  echo "ABSENT" ;;
    *)                 echo "UNKNOWN" ;;
  esac
}

session_exists_remote() {
  [[ "$(check_remote_session_state)" == "PRESENT" ]]
}

# Reset or bind per-endpoint timer & ownership state (P0-1: never inherit stale timestamps from a dead VM!)
bind_endpoint_state() {
  local ep="$1"
  local ownership="$2"
  local prev_ep=""
  if [[ -f "${ENDPOINT_FILE}" ]]; then
    prev_ep="$(cat "${ENDPOINT_FILE}" 2>/dev/null || true)"
  fi
  local now
  now="$(date +%s)"
  if [[ "${prev_ep}" != "${ep}" ]] || [[ ! -f "${STARTED_AT_FILE}" ]]; then
    echo "${ep}" > "${ENDPOINT_FILE}"
    echo "${ownership}" > "${OWNERSHIP_FILE}"
    echo "${now}" > "${STARTED_AT_FILE}"
    echo "${now}" > "${LAST_ACTIVE_FILE}"
    echo "0" > "${LAST_TOKENS_FILE}"
    echo "0" > "${LAST_KEEPALIVE_FILE}"
    log "Initialized fresh timers for endpoint '${ep}' (ownership=${ownership})."
  else
    # Same endpoint: keep original started_at budget, update ownership only if specified
    if [[ -n "${ownership}" && ! -f "${OWNERSHIP_FILE}" ]]; then
      echo "${ownership}" > "${OWNERSHIP_FILE}"
    fi
    [[ -f "${LAST_ACTIVE_FILE}" ]] || echo "${now}" > "${LAST_ACTIVE_FILE}"
    [[ -f "${LAST_TOKENS_FILE}" ]] || echo "0" > "${LAST_TOKENS_FILE}"
    [[ -f "${LAST_KEEPALIVE_FILE}" ]] || echo "0" > "${LAST_KEEPALIVE_FILE}"
  fi
}

clear_endpoint_state() {
  rm -f "${ENDPOINT_FILE}" "${OWNERSHIP_FILE}" "${STARTED_AT_FILE}" \
        "${LAST_ACTIVE_FILE}" "${LAST_TOKENS_FILE}" "${LAST_KEEPALIVE_FILE}"
}

local_health_ok() {
  # Verify both /health AND expected served model name so we never match an unrelated local service
  curl -sf --max-time 4 "http://127.0.0.1:${LOCAL_PORT}/health" >/dev/null 2>&1 || return 1
  local models_json
  if [[ -n "${VLLM_API_KEY}" ]]; then
    models_json="$(curl -sf --max-time 4 -H "Authorization: Bearer ${VLLM_API_KEY}" "http://127.0.0.1:${LOCAL_PORT}/v1/models" 2>/dev/null || true)"
  else
    models_json="$(curl -sf --max-time 4 "http://127.0.0.1:${LOCAL_PORT}/v1/models" 2>/dev/null || true)"
  fi
  grep -Fq "\"id\":\"${SERVED_MODEL_NAME}\"" <<< "${models_json}" \
    || grep -Fq "\"id\": \"${SERVED_MODEL_NAME}\"" <<< "${models_json}"
}

pid_alive_with_match() {
  local pf="$1"
  local pattern="$2"
  if [[ -f "$pf" ]]; then
    local p
    p="$(cat "$pf" 2>/dev/null || true)"
    if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then
      local cmdline
      cmdline="$(ps -p "$p" -o command= 2>/dev/null || true)"
      if [[ -z "$pattern" ]] || grep -Fq "$pattern" <<< "$cmdline"; then
        return 0
      fi
    fi
  fi
  return 1
}

stop_tunnel() {
  if [[ -S "${SSH_MUX_SOCK}" ]]; then
    ssh -S "${SSH_MUX_SOCK}" -O exit root@colab-runtime >/dev/null 2>&1 || true
  fi
  if pid_alive_with_match "${TUNNEL_PID_FILE}" "colab-runtime"; then
    local p
    p="$(cat "${TUNNEL_PID_FILE}")"
    log "Stopping local SSH tunnel (PID=${p})..."
    kill "$p" 2>/dev/null || true
    sleep 1
    if pid_alive_with_match "${TUNNEL_PID_FILE}" "colab-runtime"; then
      kill -9 "$p" 2>/dev/null || true
    fi
  fi
  rm -f "${TUNNEL_PID_FILE}" "${SSH_MUX_SOCK}"
}

# P0-4: Never blindly --force on ordinary remote exit codes; only --force when HTTP 429 is detected.
remote_exec_ssh() {
  local remote_cmd="$1"
  if [[ -S "${SSH_MUX_SOCK}" ]] && ssh -S "${SSH_MUX_SOCK}" -O check root@colab-runtime >/dev/null 2>&1; then
    local rc=0
    ssh -S "${SSH_MUX_SOCK}" -T root@colab-runtime "${remote_cmd}" || rc=$?
    if [[ "$rc" -ne 255 ]]; then
      return "$rc"
    fi
    log "SSH mux transport error (255); clearing stale socket and retrying once..."
    rm -f "${SSH_MUX_SOCK}"
  fi

  local local_ep
  local_ep="$(get_local_session_endpoint)"
  if [[ -z "${local_ep}" ]]; then
    log "ERROR: Local session '${SESSION_NAME}' is not bound; refusing SSH to avoid implicit CPU creation."
    return 1
  fi

  local err_file="${STATE_DIR}/ssh_last.err"
  local rc=0
  colab ssh -s "${SESSION_NAME}" -i "${SSH_KEY_PATH}" -- "${remote_cmd}" 2> >(tee "${err_file}" >&2) || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    rm -f "${err_file}"
    return 0
  fi

  # Retry with --force ONLY on genuine HTTP 429 / already-active SSH session
  if grep -Eq "HTTP 429|Already-active SSH session|SSH session limit reached" "${err_file}" 2>/dev/null; then
    log "Detected Colab SSH 429 slot contention; waiting 3s and retrying once with --force..."
    sleep 3
    rc=0
    colab ssh -s "${SESSION_NAME}" -i "${SSH_KEY_PATH}" --force -- "${remote_cmd}" || rc=$?
  fi
  rm -f "${err_file}"
  return "$rc"
}

start_tunnel() {
  if pid_alive_with_match "${TUNNEL_PID_FILE}" "colab-runtime" && local_health_ok; then
    log "Local SSH tunnel already healthy on http://127.0.0.1:${LOCAL_PORT}/v1"
    return 0
  fi

  local local_ep
  local_ep="$(get_local_session_endpoint)"
  if [[ -z "${local_ep}" ]]; then
    log "ERROR: Local session '${SESSION_NAME}' missing; cannot open tunnel safely."
    return 1
  fi

  stop_tunnel
  local colab_bin
  colab_bin="$(command -v colab)"

  local attempt
  for attempt in 1 2; do
    local proxy_cmd="${colab_bin} ssh --proxy-mode -s ${SESSION_NAME} -i ${SSH_KEY_PATH}"
    if [[ "$attempt" -eq 2 ]]; then
      proxy_cmd="${colab_bin} ssh --proxy-mode --force -s ${SESSION_NAME} -i ${SSH_KEY_PATH}"
      log "Retrying SSH tunnel with --force due to 429..."
    else
      log "Opening multiplexed SSH tunnel 127.0.0.1:${LOCAL_PORT} -> Colab:${REMOTE_PORT}..."
    fi

    : > "${TUNNEL_LOG_FILE}"
    ssh -N -M -S "${SSH_MUX_SOCK}" \
      -o "ProxyCommand=${proxy_cmd}" \
      -o "StrictHostKeyChecking=no" \
      -o "UserKnownHostsFile=/dev/null" \
      -o "ServerAliveInterval=15" \
      -o "ServerAliveCountMax=3" \
      -o "ExitOnForwardFailure=yes" \
      -o "LogLevel=ERROR" \
      -i "${SSH_KEY_PATH}" \
      -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
      root@colab-runtime >>"${TUNNEL_LOG_FILE}" 2>&1 </dev/null &
    local tpid=$!
    echo "$tpid" > "${TUNNEL_PID_FILE}"

    for _ in $(seq 1 20); do
      if ! kill -0 "$tpid" 2>/dev/null; then
        break
      fi
      if local_health_ok; then
        log "Tunnel READY! OpenAI API: http://127.0.0.1:${LOCAL_PORT}/v1"
        return 0
      fi
      sleep 1
    done

    if kill -0 "$tpid" 2>/dev/null; then
      log "WARNING: Tunnel process alive (PID=${tpid}) but /health or model '${SERVED_MODEL_NAME}' not yet 200."
      return 1
    fi

    if [[ "$attempt" -eq 1 ]] && grep -Eq "HTTP 429|Already-active SSH session|SSH session limit reached" "${TUNNEL_LOG_FILE}" 2>/dev/null; then
      rm -f "${TUNNEL_PID_FILE}" "${SSH_MUX_SOCK}"
      sleep 3
      continue
    fi

    log "SSH tunnel exited early. Recent tunnel log:"
    tail -n 20 "${TUNNEL_LOG_FILE}" || true
    rm -f "${TUNNEL_PID_FILE}" "${SSH_MUX_SOCK}"
    return 1
  done
  return 1
}

build_remote_env_payload() {
  cat <<EOF
MODEL_ID=$(printf '%q' "${MODEL_ID}")
SERVED_MODEL_NAME=$(printf '%q' "${SERVED_MODEL_NAME}")
MAX_MODEL_LEN=$(printf '%q' "${MAX_MODEL_LEN}")
KV_CACHE_DTYPE=$(printf '%q' "${KV_CACHE_DTYPE}")
INDEXER_KV_DTYPE=$(printf '%q' "${INDEXER_KV_DTYPE}")
MTP_TOKENS=$(printf '%q' "${MTP_TOKENS}")
GPU_MEM_UTIL=$(printf '%q' "${GPU_MEM_UTIL}")
REMOTE_PORT=$(printf '%q' "${REMOTE_PORT}")
VLLM_EXTRA_ARGS=$(printf '%q' "${VLLM_EXTRA_ARGS}")
VLLM_API_KEY=$(printf '%q' "${VLLM_API_KEY}")
ENABLE_CLOUDFLARED=$(printf '%q' "${ENABLE_CLOUDFLARED}")
CLOUDFLARE_TUNNEL_TOKEN=$(printf '%q' "${CLOUDFLARE_TUNNEL_TOKEN}")
CLOUDFLARE_PUBLIC_URL=$(printf '%q' "${CLOUDFLARE_PUBLIC_URL}")
PERSIST_BACKEND=$(printf '%q' "${PERSIST_BACKEND}")
AUTO_SNAPSHOT_ON_FIRST_RUN=$(printf '%q' "${AUTO_SNAPSHOT_ON_FIRST_RUN}")
GDRIVE_MOUNT_DIR=$(printf '%q' "${GDRIVE_MOUNT_DIR}")
GCS_BUCKET=$(printf '%q' "${GCS_BUCKET}")
RCLONE_REMOTE=$(printf '%q' "${RCLONE_REMOTE}")
HF_TOKEN=$(printf '%q' "${HF_TOKEN}")
EOF
}

sync_remote_assets() {
  log "Uploading bootstrap & config bundle to Colab session '${SESSION_NAME}' (single SSH stream)..."
  local stage_dir="${STATE_DIR}/bundle"
  rm -rf "${stage_dir}"
  mkdir -p "${stage_dir}"
  build_remote_env_payload > "${stage_dir}/qwen4_remote.env"
  chmod 600 "${stage_dir}/qwen4_remote.env"
  cp "${ROOT_DIR}/remote/bootstrap.sh" "${stage_dir}/bootstrap.sh"
  cp "${ROOT_DIR}/remote/snapshot.sh" "${stage_dir}/snapshot.sh"
  chmod 755 "${stage_dir}/bootstrap.sh" "${stage_dir}/snapshot.sh"

  if [[ "${PERSIST_BACKEND}" == "gcs" && -n "${GCS_SA_KEY}" && -f "${GCS_SA_KEY}" ]]; then
    cp "${GCS_SA_KEY}" "${stage_dir}/gcs-sa.json"
    chmod 600 "${stage_dir}/gcs-sa.json"
  fi
  if [[ "${PERSIST_BACKEND}" == "gdrive-rclone" && -n "${RCLONE_CONF}" && -f "${RCLONE_CONF}" ]]; then
    cp "${RCLONE_CONF}" "${stage_dir}/rclone.conf"
    chmod 600 "${stage_dir}/rclone.conf"
  fi

  local b64_tar
  b64_tar="$( (cd "${stage_dir}" && COPYFILE_DISABLE=1 tar -czf - *) | base64 | tr -d '\n' )"
  rm -rf "${stage_dir}"

  remote_exec_ssh "echo '${b64_tar}' | base64 -d | tar --no-overwrite-dir -xzf - -C /tmp && chmod 1777 /tmp && chmod 600 /tmp/qwen4_remote.env /tmp/gcs-sa.json /tmp/rclone.conf 2>/dev/null || true; chmod 755 /tmp/bootstrap.sh /tmp/snapshot.sh"
}

ensure_drive_mounted() {
  if [[ "${PERSIST_BACKEND}" != "gdrive-mount" ]]; then
    return 0
  fi
  if remote_exec_ssh "mountpoint -q /content/drive && timeout 8 ls /content/drive/MyDrive >/dev/null 2>&1" 2>/dev/null; then
    log "Google Drive mount verified healthy at /content/drive/MyDrive."
    return 0
  fi
  log "Mounting Google Drive on Colab session '${SESSION_NAME}' -> /content/drive..."
  colab drivemount -s "${SESSION_NAME}" || return 1
  remote_exec_ssh "mountpoint -q /content/drive && timeout 8 ls /content/drive/MyDrive >/dev/null 2>&1"
}

allocate_session() {
  local wait_mode="${1:-0}"
  local rstate
  rstate="$(check_remote_session_state)"
  if [[ "${rstate}" == "PRESENT" ]]; then
    local ep
    ep="$(get_local_session_endpoint)"
    bind_endpoint_state "${ep}" "$(cat "${OWNERSHIP_FILE}" 2>/dev/null || echo managed)"
    log "Colab session '${SESSION_NAME}' (${ep}) is already active."
    return 0
  fi
  if [[ "${rstate}" == "UNKNOWN" ]]; then
    log "ERROR: Cannot query Colab backend (UNKNOWN state); refusing to create duplicate VM."
    return 1
  fi

  local attempt=1
  local max_wait_attempts="${MAX_WAIT_ATTEMPTS:-8}"
  local backoff_sec=60
  local IFS=','
  read -r -a candidates <<< "${GPU_FALLBACK_ORDER}"
  unset IFS

  while true; do
    for spec in "${candidates[@]}"; do
      local gpu="${spec%%:*}"
      local shape="${spec#*:}"
      [[ "$shape" == "$spec" ]] && shape="std"
      local label="${gpu}"
      local alloc_ok=0
      if [[ "${shape}" == "hm" ]]; then
        label="${gpu} (High-RAM)"
        log "Allocating Colab ${label} for '${SESSION_NAME}' (round ${attempt}/${max_wait_attempts})..."
        if COLAB_CLI_REQUEST_TIMEOUT="${COLAB_REQUEST_TIMEOUT}" \
           COLAB_CLI_ASSIGN_RETRIES="${COLAB_ASSIGN_RETRIES}" \
           COLAB_CLI_RETRY_BACKOFF="15" \
           colab new -s "${SESSION_NAME}" --gpu "${gpu}" --high-mem; then
          alloc_ok=1
        fi
      else
        log "Allocating Colab ${label} for '${SESSION_NAME}' (round ${attempt}/${max_wait_attempts})..."
        if COLAB_CLI_REQUEST_TIMEOUT="${COLAB_REQUEST_TIMEOUT}" \
           COLAB_CLI_ASSIGN_RETRIES="${COLAB_ASSIGN_RETRIES}" \
           COLAB_CLI_RETRY_BACKOFF="15" \
           colab new -s "${SESSION_NAME}" --gpu "${gpu}"; then
          alloc_ok=1
        fi
      fi
      if [[ "${alloc_ok}" -eq 1 ]]; then
        local new_ep
        new_ep="$(get_local_session_endpoint)"
        bind_endpoint_state "${new_ep}" "managed"
        log "Successfully allocated ${label} (${new_ep})!"
        return 0
      fi
      # Re-check server assignments after 503/timeout in case backend succeeded asynchronously
      local orphan_ep
      orphan_ep="$("${COLAB_PY}" - <<'PY' 2>/dev/null || true
from colab_cli.common import state
try:
    assigns = state.client.list_assignments()
    if assigns:
        print(assigns[0].endpoint)
except Exception:
    pass
PY
)"
      if [[ -n "${orphan_ep}" ]]; then
        log "Detected server-side assignment '${orphan_ep}' created despite error; attaching cleanly..."
        cmd_attach "${orphan_ep}" "managed" && return 0
      fi
      log "${label} unavailable; trying next candidate in GPU_FALLBACK_ORDER..."
    done

    if [[ "${wait_mode}" -ne 1 ]]; then
      log "ERROR: All candidates in GPU_FALLBACK_ORDER (${GPU_FALLBACK_ORDER}) unavailable. Tip: connect in Colab Web UI then run './colabctl.sh takeover'."
      return 1
    fi
    if (( attempt >= max_wait_attempts )); then
      log "ERROR: Reached max wait rounds (${max_wait_attempts}). Stopping to avoid Colab anti-abuse throttling."
      return 1
    fi
    log "All GPU tiers unavailable; backing off ${backoff_sec}s before round $((attempt + 1))..."
    sleep "${backoff_sec}"
    if (( backoff_sec < 300 )); then
      backoff_sec=$(( backoff_sec * 2 ))
      (( backoff_sec > 300 )) && backoff_sec=300
    fi
    attempt=$((attempt + 1))
  done
}

# Attach an existing server assignment without disturbing running kernels (preserves kernel_id if same endpoint)
cmd_attach() {
  require_prereqs
  local target_endpoint="${1:-}"
  local ownership="${2:-attached}"

  log "Attaching live server assignment to local session name '${SESSION_NAME}'..."
  local attached_ep
  attached_ep="$("${COLAB_PY}" - "${SESSION_NAME}" "${target_endpoint}" <<'PY'
import sys
from colab_cli.common import state
from colab_cli.state import SessionState

sess_name = sys.argv[1]
target_ep = sys.argv[2].strip()

assignments = state.client.list_assignments()
if not assignments:
    print("ERROR: No active assignments found on Colab server.", file=sys.stderr)
    sys.exit(1)

chosen = None
if target_ep:
    chosen = next((a for a in assignments if a.endpoint == target_ep), None)
    if not chosen:
        print(f"ERROR: Endpoint '{target_ep}' not found. Active: {[a.endpoint for a in assignments]}", file=sys.stderr)
        sys.exit(1)
elif len(assignments) == 1:
    chosen = assignments[0]
else:
    print("ERROR: Multiple active Colab assignments found; specify exact endpoint:", file=sys.stderr)
    for a in assignments:
        print(f"  - {a.endpoint} ({a.accelerator.value} / {a.machine_shape.name})", file=sys.stderr)
    sys.exit(1)

prev = state.store.get(sess_name)
keep_kernel = prev.kernel_id if (prev and prev.endpoint == chosen.endpoint) else None
keep_session = prev.session_id if (prev and prev.endpoint == chosen.endpoint) else None

s = SessionState(
    name=sess_name,
    token=chosen.runtime_proxy_info.token,
    url=chosen.runtime_proxy_info.url,
    endpoint=chosen.endpoint,
    token_expires_at=chosen.runtime_proxy_info.expires_at(),
    variant=chosen.variant.name,
    accelerator=chosen.accelerator.value,
    machine_shape=chosen.machine_shape.name,
    kernel_id=keep_kernel,
    session_id=keep_session,
)
state.store.add(s)
print(f"Attached '{sess_name}' -> {s.endpoint} ({s.accelerator} / {s.machine_shape})", file=sys.stderr)
print(s.endpoint)
PY
)" || return 1

  bind_endpoint_state "${attached_ep}" "${ownership}"
  log "Attached! Endpoint='${attached_ep}', ownership='${ownership}'."
}

cmd_check() {
  echo "=== 1. Script Syntax & Permissions ==="
  bash -n "${ROOT_DIR}/colabctl.sh" "${ROOT_DIR}/remote/bootstrap.sh" "${ROOT_DIR}/remote/snapshot.sh" && echo "Shell scripts syntax: OK"
  python3 -m py_compile "${ROOT_DIR}/bench.py" && echo "bench.py syntax:      OK"
  echo ""
  echo "=== 2. Active config.env Summary ==="
  echo "SESSION_NAME:         ${SESSION_NAME}"
  echo "GPU_FALLBACK_ORDER:   ${GPU_FALLBACK_ORDER}"
  echo "MODEL_ID:             ${MODEL_ID}"
  echo "MAX_MODEL_LEN:        ${MAX_MODEL_LEN}"
  echo "KV_CACHE_DTYPE:       ${KV_CACHE_DTYPE} (indexer: ${INDEXER_KV_DTYPE})"
  echo "MTP_TOKENS:           ${MTP_TOKENS}"
  echo "PERSIST_BACKEND:      ${PERSIST_BACKEND} (${GDRIVE_MOUNT_DIR})"
  echo "KEEPALIVE / IDLE / MAX: ${KEEPALIVE_INTERVAL_MIN}m / ${IDLE_TIMEOUT_MIN}m / ${MAX_UPTIME_HOURS}h"
  echo "LOCAL_PORT:           127.0.0.1:${LOCAL_PORT} (cloudflared=${ENABLE_CLOUDFLARED})"
  echo ""
  echo "=== 3. Local Prerequisites ==="
  if [[ -f "${SSH_KEY_PATH}" ]]; then
    local key_type
    key_type="$(awk '{print $1}' "${SSH_KEY_PATH}.pub" 2>/dev/null || echo unknown)"
    echo "SSH Key:              OK (${SSH_KEY_PATH}, type=${key_type})"
  else
    echo "SSH Key:              MISSING (${SSH_KEY_PATH})"
  fi
  if lsof -iTCP:"${LOCAL_PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port ${LOCAL_PORT}:            IN USE"
  else
    echo "Port ${LOCAL_PORT}:            FREE"
  fi
  echo ""
  echo "=== 4. Colab Auth, Balance & Live Sessions (Read-Only) ==="
  colab whoami | grep -E '^(Auth provider|Email|Expires in):' || true
  colab usage || true
  colab sessions || true
}

# One-command Web-UI takeover: never calls colab new!
cmd_takeover() {
  require_prereqs
  local target_endpoint=""
  local enable_watchdog=1
  for arg in "$@"; do
    case "$arg" in
      --no-watchdog) enable_watchdog=0 ;;
      -*) die "Unknown option for takeover: ${arg}" ;;
      *) target_endpoint="$arg" ;;
    esac
  done

  cmd_attach "${target_endpoint}" "attached" || die "Takeover attach failed."

  if local_health_ok; then
    log "Endpoint already healthy on http://127.0.0.1:${LOCAL_PORT}/v1!"
    if [[ "${enable_watchdog}" -eq 1 ]]; then
      cmd_watchdog_start
    fi
    cmd_url
    return 0
  fi

  ensure_drive_mounted || die "Failed to mount Google Drive."
  sync_remote_assets || die "Failed to upload bootstrap bundle."
  log "Running remote bootstrap (restore + vLLM launch)..."
  remote_exec_ssh "bash /tmp/bootstrap.sh" || die "Remote bootstrap failed."
  start_tunnel || die "Failed to establish local SSH tunnel."

  if [[ "${enable_watchdog}" -eq 1 ]]; then
    cmd_watchdog_start
  fi

  log "Takeover complete!"
  cmd_url
  colab usage || true
}

cmd_up() {
  require_prereqs
  local wait_mode=0
  local enable_watchdog=1
  for arg in "$@"; do
    case "$arg" in
      --wait) wait_mode=1 ;;
      --no-watchdog) enable_watchdog=0 ;;
      *) die "Unknown option for up: ${arg}" ;;
    esac
  done

  local rstate
  rstate="$(check_remote_session_state)"
  if [[ "${rstate}" == "PRESENT" ]] && local_health_ok; then
    local ep
    ep="$(get_local_session_endpoint)"
    bind_endpoint_state "${ep}" "$(cat "${OWNERSHIP_FILE}" 2>/dev/null || echo managed)"
    log "Session '${SESSION_NAME}' (${ep}) and local endpoint http://127.0.0.1:${LOCAL_PORT}/v1 are already READY."
    if [[ "${enable_watchdog}" -eq 1 ]]; then
      cmd_watchdog_start
    fi
    cmd_url
    return 0
  fi

  allocate_session "${wait_mode}" || die "Could not allocate Colab session."
  ensure_drive_mounted || die "Failed to mount Google Drive."
  sync_remote_assets || die "Failed to upload bootstrap bundle."

  log "Running remote bootstrap (restore/install + vLLM launch)..."
  remote_exec_ssh "bash /tmp/bootstrap.sh" || die "Remote bootstrap failed."

  start_tunnel || die "Failed to open local SSH tunnel."

  if [[ "${enable_watchdog}" -eq 1 ]]; then
    cmd_watchdog_start
  fi

  log "All set! Endpoint: http://127.0.0.1:${LOCAL_PORT}/v1 (model: ${SERVED_MODEL_NAME})"
  cmd_url
  colab usage || true
}

cmd_down() {
  cmd_watchdog_stop
  stop_tunnel
  local rstate
  rstate="$(check_remote_session_state)"
  if [[ "${rstate}" == "PRESENT" ]]; then
    log "Stopping Colab session '${SESSION_NAME}'..."
    colab stop -s "${SESSION_NAME}" || true
  else
    log "No active bound Colab session named '${SESSION_NAME}' (state=${rstate})."
  fi
  clear_endpoint_state
  colab usage || true
}

# P0-2 & P0-3: Strict explicit error propagation + 3-state check + attached ownership safety
cmd_recover() {
  require_prereqs || return 1
  local ownership
  ownership="$(cat "${OWNERSHIP_FILE}" 2>/dev/null || echo attached)"
  local rstate
  rstate="$(check_remote_session_state)"
  log "Running auto-recovery check for '${SESSION_NAME}' (state=${rstate}, ownership=${ownership})..."

  if [[ "${rstate}" == "UNKNOWN" ]]; then
    log "Colab backend query failed (UNKNOWN); skipping recovery this cycle without touching VM."
    return 1
  fi

  if [[ "${rstate}" == "PRESENT" ]]; then
    if remote_exec_ssh "curl -sf --max-time 4 http://127.0.0.1:${REMOTE_PORT}/health >/dev/null" 2>/dev/null; then
      log "Remote vLLM is healthy; reconnecting local SSH tunnel..."
      start_tunnel || return 1
      local_health_ok || return 1
      return 0
    fi
    log "Remote session exists but vLLM is not healthy; checking Drive and re-running bootstrap..."
    ensure_drive_mounted || return 1
    sync_remote_assets || return 1
    remote_exec_ssh "bash /tmp/bootstrap.sh" || return 1
    start_tunnel || return 1
    local_health_ok || return 1
    return 0
  fi

  # Strictly require exact ABSENT before treating VM as gone
  if [[ "${rstate}" != "ABSENT" ]]; then
    log "Unexpected backend state (${rstate}); skipping recovery safely without exiting Watchdog."
    return 1
  fi

  # rstate == ABSENT
  stop_tunnel
  if [[ "${ownership}" == "attached" && "${ALLOW_REBUILD_ATTACHED}" != "1" ]]; then
    log "Attached Web session is gone (ABSENT). Not calling 'colab new' automatically (ownership=attached). Reconnect in Colab Web UI then run './colabctl.sh takeover'."
    return 2
  fi

  log "Managed session '${SESSION_NAME}' is gone (reclaimed/stopped); attempting rebuild..."
  allocate_session 0 || return 1
  ensure_drive_mounted || return 1
  sync_remote_assets || return 1
  remote_exec_ssh "bash /tmp/bootstrap.sh" || return 1
  start_tunnel || return 1
  local_health_ok || return 1
  return 0
}

cmd_status() {
  echo "=== Colab Account & Sessions ==="
  colab sessions || true
  colab usage || true
  echo ""
  echo "=== Local Tunnel & Watchdog ==="
  if [[ -f "${ENDPOINT_FILE}" ]]; then
    echo "Bound EP: $(cat "${ENDPOINT_FILE}") (ownership=$(cat "${OWNERSHIP_FILE}" 2>/dev/null || echo unknown))"
  fi
  if pid_alive_with_match "${TUNNEL_PID_FILE}" "colab-runtime"; then
    echo "Tunnel:   RUNNING (PID=$(cat "${TUNNEL_PID_FILE}"), http://127.0.0.1:${LOCAL_PORT}/v1)"
  else
    echo "Tunnel:   STOPPED"
  fi
  if pid_alive_with_match "${WATCHDOG_PID_FILE}" "_watchdog-loop"; then
    echo "Watchdog: RUNNING (PID=$(cat "${WATCHDOG_PID_FILE}"), keepalive=${KEEPALIVE_INTERVAL_MIN}m, idle=${IDLE_TIMEOUT_MIN}m, max_uptime=${MAX_UPTIME_HOURS}h)"
  else
    echo "Watchdog: STOPPED"
  fi
  if [[ -f "${STARTED_AT_FILE}" ]]; then
    local now started elapsed_min last_ka ka_ago
    now="$(date +%s)"
    started="$(cat "${STARTED_AT_FILE}")"
    elapsed_min=$(( (now - started) / 60 ))
    echo "Uptime:   ${elapsed_min} min (budget cap: ${MAX_UPTIME_HOURS}h)"
    last_ka="$(cat "${LAST_KEEPALIVE_FILE}" 2>/dev/null || echo 0)"
    if (( last_ka > 0 )); then
      ka_ago=$(( (now - last_ka) / 60 ))
      echo "KeepAlive: last OK ${ka_ago}m ago (interval: ${KEEPALIVE_INTERVAL_MIN}m)"
    fi
  fi
  echo ""
  echo "=== Endpoint Health ==="
  if local_health_ok; then
    echo "API Health: OK"
    if [[ -n "${VLLM_API_KEY}" ]]; then
      curl -sf --max-time 5 -H "Authorization: Bearer ${VLLM_API_KEY}" "http://127.0.0.1:${LOCAL_PORT}/v1/models" | python3 -m json.tool 2>/dev/null || true
    else
      curl -sf --max-time 5 "http://127.0.0.1:${LOCAL_PORT}/v1/models" | python3 -m json.tool 2>/dev/null || true
    fi
  else
    echo "API Health: UNREACHABLE"
  fi
  if [[ "$(check_remote_session_state)" == "PRESENT" ]]; then
    echo ""
    echo "=== Remote GPU & Public URL ==="
    if [[ -n "${CLOUDFLARE_TUNNEL_TOKEN}" && -n "${CLOUDFLARE_PUBLIC_URL}" ]]; then
      remote_exec_ssh \
        "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv; if pgrep -x cloudflared >/dev/null 2>&1; then echo 'Cloudflare URL (Fixed): ${CLOUDFLARE_PUBLIC_URL}'; else echo 'Cloudflare URL (Fixed): NOT RUNNING'; fi" 2>/dev/null || true
    else
      remote_exec_ssh \
        "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv; CF_URL=\$(grep -Eo 'https://[a-zA-Z0-9-]+\\.trycloudflare\\.com' /tmp/cloudflared.log 2>/dev/null | head -n 1 || true); echo \"Cloudflare URL: \${CF_URL:-disabled/not-ready}\"" 2>/dev/null || true
    fi
  fi
}

cmd_url() {
  require_prereqs
  echo "Local OpenAI:     http://127.0.0.1:${LOCAL_PORT}/v1"
  echo "Local Anthropic:  http://127.0.0.1:${LOCAL_PORT}"
  if [[ -n "${CLOUDFLARE_TUNNEL_TOKEN}" && -n "${CLOUDFLARE_PUBLIC_URL}" ]]; then
    echo "Public OpenAI:    ${CLOUDFLARE_PUBLIC_URL}/v1 (Fixed Named Tunnel)"
    echo "Public Anthropic: ${CLOUDFLARE_PUBLIC_URL} (Fixed Named Tunnel)"
    return 0
  fi
  if [[ "$(check_remote_session_state)" == "PRESENT" ]]; then
    local cf_url
    cf_url="$(remote_exec_ssh "grep -Eo 'https://[a-zA-Z0-9-]+\\.trycloudflare\\.com' /tmp/cloudflared.log 2>/dev/null | head -n 1 || true" 2>/dev/null || true)"
    if [[ -n "$cf_url" ]]; then
      echo "Public OpenAI:    ${cf_url}/v1"
      echo "Public Anthropic: ${cf_url}"
    else
      echo "Public URL:       (not enabled or not started)"
    fi
  fi
}

cmd_logs() {
  local lines="${1:-80}"
  require_prereqs
  remote_exec_ssh "tail -n ${lines} /tmp/vllm.log"
}

cmd_snapshot() {
  require_prereqs
  [[ "$(check_remote_session_state)" == "PRESENT" ]] || die "Session '${SESSION_NAME}' is not running."
  sync_remote_assets
  log "Running remote snapshot to ${PERSIST_BACKEND}..."
  remote_exec_ssh "bash /tmp/snapshot.sh"
}

cmd_bench() {
  LOCAL_PORT="${LOCAL_PORT}" SERVED_MODEL_NAME="${SERVED_MODEL_NAME}" VLLM_API_KEY="${VLLM_API_KEY}" \
    python3 "${ROOT_DIR}/bench.py"
}

cmd_ssh() {
  require_prereqs
  exec colab ssh -s "${SESSION_NAME}" -i "${SSH_KEY_PATH}"
}

cmd_watchdog_start() {
  if pid_alive_with_match "${WATCHDOG_PID_FILE}" "_watchdog-loop"; then
    log "Watchdog already running (PID=$(cat "${WATCHDOG_PID_FILE}"))."
    return 0
  fi
  # Ensure endpoint state is bound before Watchdog starts so stale timers from old VMs can NEVER trigger!
  local ep
  ep="$(get_local_session_endpoint)"
  if [[ -n "${ep}" ]]; then
    bind_endpoint_state "${ep}" "$(cat "${OWNERSHIP_FILE}" 2>/dev/null || echo attached)"
  fi
  nohup "$0" _watchdog-loop >>"${WATCHDOG_LOG_FILE}" 2>&1 </dev/null &
  local wpid=$!
  echo "$wpid" > "${WATCHDOG_PID_FILE}"
  log "Watchdog started (PID=${wpid}, keepalive=${KEEPALIVE_INTERVAL_MIN}m, idle_stop=${IDLE_TIMEOUT_MIN}m, max_uptime=${MAX_UPTIME_HOURS}h, log=${WATCHDOG_LOG_FILE})."
}

cmd_watchdog_stop() {
  if pid_alive_with_match "${WATCHDOG_PID_FILE}" "_watchdog-loop"; then
    local p
    p="$(cat "${WATCHDOG_PID_FILE}")"
    log "Stopping watchdog (PID=${p})..."
    kill "$p" 2>/dev/null || true
    sleep 1
  fi
  rm -f "${WATCHDOG_PID_FILE}"
}

run_keepalive_heartbeat() {
  local now="$1"
  local started="$2"
  local last_active="$3"
  local out
  if out="$(echo "import urllib.request; print('ka:', urllib.request.urlopen('http://127.0.0.1:${REMOTE_PORT}/health', timeout=5).status)" \
     | colab exec -s "${SESSION_NAME}" 2>&1)"; then
    echo "${now}" > "${LAST_KEEPALIVE_FILE}"
    log "Kernel keepalive heartbeat OK (uptime=$(( (now - started) / 60 ))m/${MAX_UPTIME_HOURS}h, idle=$(( (now - last_active) / 60 ))m)."
    return 0
  else
    log "Kernel keepalive warning: ${out}"
    return 1
  fi
}

cmd_watchdog_loop() {
  log "Watchdog loop started (ep=$(cat "${ENDPOINT_FILE}" 2>/dev/null || echo none), ownership=$(cat "${OWNERSHIP_FILE}" 2>/dev/null || echo unknown), interval=${WATCHDOG_INTERVAL_SEC}s, keepalive=${KEEPALIVE_INTERVAL_MIN}m, idle=${IDLE_TIMEOUT_MIN}m, max_uptime=${MAX_UPTIME_HOURS}h)."
  local init_now
  init_now="$(date +%s)"
  [[ -f "${STARTED_AT_FILE}" ]] || echo "${init_now}" > "${STARTED_AT_FILE}"
  [[ -f "${LAST_ACTIVE_FILE}" ]] || echo "${init_now}" > "${LAST_ACTIVE_FILE}"
  [[ -f "${LAST_TOKENS_FILE}" ]] || echo "0" > "${LAST_TOKENS_FILE}"
  [[ -f "${LAST_KEEPALIVE_FILE}" ]] || echo "0" > "${LAST_KEEPALIVE_FILE}"

  # Perform an initial keepalive heartbeat right away to lock in a single reused kernel_id and verify liveness
  if [[ "${KEEPALIVE_INTERVAL_MIN}" -gt 0 ]]; then
    run_keepalive_heartbeat "${init_now}" "$(cat "${STARTED_AT_FILE}")" "$(cat "${LAST_ACTIVE_FILE}")" || true
  fi

  while true; do
    sleep "${WATCHDOG_INTERVAL_SEC}"
    local now started last_active
    now="$(date +%s)"
    started="$(cat "${STARTED_AT_FILE}" 2>/dev/null || echo "$now")"
    last_active="$(cat "${LAST_ACTIVE_FILE}" 2>/dev/null || echo "$now")"

    # 1. Daily max uptime guard
    if [[ "${MAX_UPTIME_HOURS}" -gt 0 ]]; then
      local max_sec=$(( MAX_UPTIME_HOURS * 3600 ))
      if (( now - started >= max_sec )); then
        log "Max uptime (${MAX_UPTIME_HOURS}h) reached! Triggering automatic shutdown to protect compute units."
        rm -f "${WATCHDOG_PID_FILE}"
        cmd_down
        exit 0
      fi
    fi

    # 2. Health check & Prometheus metrics idle detection
    local metrics=""
    if ! metrics="$(curl -sf --max-time 5 "http://127.0.0.1:${LOCAL_PORT}/metrics" 2>/dev/null)"; then
      log "Endpoint unreachable! Running auto-recovery..."
      local rrc=0
      cmd_recover || rrc=$?
      if [[ "$rrc" -eq 2 ]]; then
        log "Attached Web runtime is gone; stopping Watchdog cleanly."
        rm -f "${WATCHDOG_PID_FILE}"
        exit 0
      elif [[ "$rrc" -ne 0 ]]; then
        log "Recovery attempt failed (rc=${rrc}); will retry next cycle."
      fi
      continue
    fi

    # P0-5: Parse vLLM Prometheus metrics strictly; emit UNKNOWN if metrics missing
    local stats
    stats="$(python3 -c '
import re, sys
text = sys.stdin.read()
running = 0.0
tokens = 0.0
matched = 0
for line in text.splitlines():
    if line.startswith("#"):
        continue
    if line.startswith("vllm:num_requests_running") or line.startswith("vllm:num_requests_waiting"):
        m = re.search(r"([0-9.eE+-]+)\s*$", line)
        if m:
            running += float(m.group(1))
            matched += 1
    elif line.startswith("vllm:generation_tokens_total") or line.startswith("vllm:prompt_tokens_total"):
        m = re.search(r"([0-9.eE+-]+)\s*$", line)
        if m:
            tokens += float(m.group(1))
            matched += 1
if matched == 0:
    print("UNKNOWN")
else:
    print(f"{int(running)} {int(tokens)}")
' <<< "$metrics" 2>/dev/null || echo "UNKNOWN")"

    if [[ "${stats}" == "UNKNOWN" ]]; then
      log "WARNING: Could not parse vLLM /metrics counters; skipping idle-shutdown check this cycle."
    else
      local active_reqs total_tokens prev_tokens
      active_reqs="$(awk '{print $1}' <<< "$stats")"
      total_tokens="$(awk '{print $2}' <<< "$stats")"
      prev_tokens="$(cat "${LAST_TOKENS_FILE}" 2>/dev/null || echo "0")"

      if (( active_reqs > 0 )) || [[ "${total_tokens}" != "${prev_tokens}" ]]; then
        echo "${total_tokens}" > "${LAST_TOKENS_FILE}"
        echo "${now}" > "${LAST_ACTIVE_FILE}"
        last_active="${now}"
      fi

      if [[ "${IDLE_TIMEOUT_MIN}" -gt 0 ]]; then
        local idle_sec=$(( now - last_active ))
        local limit_sec=$(( IDLE_TIMEOUT_MIN * 60 ))
        if (( idle_sec >= limit_sec )); then
          log "Idle for $((idle_sec / 60))m (>= ${IDLE_TIMEOUT_MIN}m). Auto-stopping Colab session to save compute units."
          rm -f "${WATCHDOG_PID_FILE}"
          cmd_down
          exit 0
        fi
      fi
    fi

    # 3. Kernel liveness heartbeat (refreshes 3600s runtime_proxy_token + generates Jupyter kernel activity)
    if [[ "${KEEPALIVE_INTERVAL_MIN}" -gt 0 ]]; then
      local last_ka ka_sec
      last_ka="$(cat "${LAST_KEEPALIVE_FILE}" 2>/dev/null || echo "0")"
      ka_sec=$(( KEEPALIVE_INTERVAL_MIN * 60 ))
      if (( now - last_ka >= ka_sec )); then
        run_keepalive_heartbeat "${now}" "${started}" "${last_active}" || true
        # Also verify cloudflared stays alive if public tunnel is enabled
        if [[ "${ENABLE_CLOUDFLARED}" == "1" ]]; then
          if ! remote_exec_ssh "pgrep -x cloudflared >/dev/null 2>&1" 2>/dev/null; then
            if [[ -n "${CLOUDFLARE_TUNNEL_TOKEN}" ]]; then
              log "Detected Cloudflare Named Tunnel stopped; restarting onto fixed domain..."
              remote_exec_ssh "bash -c 'source /tmp/qwen4_remote.env && TUNNEL_TOKEN=\"\${CLOUDFLARE_TUNNEL_TOKEN}\" nohup cloudflared tunnel --no-autoupdate --protocol http2 --logfile /tmp/cloudflared.log run >/dev/null 2>&1 </dev/null &'" 2>/dev/null || true
            else
              log "Detected cloudflared stopped; restarting HTTP/2 quick tunnel..."
              remote_exec_ssh "nohup cloudflared tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:${REMOTE_PORT} --logfile /tmp/cloudflared.log >/dev/null 2>&1 </dev/null &" 2>/dev/null || true
            fi
          fi
        fi
      fi
    fi
  done
}

usage() {
  cat <<EOF
Usage: ./colabctl.sh <command> [options]

Commands:
  takeover [endpoint] [--no-watchdog]  【推荐】一键接管已在浏览器连好的 G4/A100，从 Drive 恢复并启动保活（绝不调 colab new）
  up [--wait] [--no-watchdog]          通过 CLI 按 GPU_FALLBACK_ORDER 分配、挂载 Drive、启动 Qwen4 并打通本地/公网端口
  attach [endpoint]                    仅绑定浏览器已有会话到本地别名（不中断现有内核、保留已有 kernel_id）
  check                                只读体检本地脚本、配置、SSH 密钥、端口及 Colab 余额/会话状态
  down                                 一键关闭隧道、守护并停止 Colab 实例（立刻停表止损）
  status                               查看 Colab 余额/扣费率、保活心跳、本地隧道、GPU 显存及模型健康状态
  url                                  快速打印本地与 Cloudflare 公网 OpenAI / Anthropic 接入地址
  logs [N]                             查看远端 vLLM 最近 N 行日志（默认 80）
  recover                              断线自动自愈（三态检测 + 隧道重连 + vLLM 重启）
  snapshot                             将当前环境（vllm venv + SM 专属 JIT 缓存）与权重同步到 Google Drive / GCS
  bench                                对本地 http://127.0.0.1:${LOCAL_PORT}/v1 进行流式速度与 TTFT 实测
  watchdog-start                       启动后台守护（10m Kernel 保活 + 隧道自愈 + 空闲自动关机 + 8h 预算上限）
  watchdog-stop                        停止后台守护
  ssh                                  进入远端 Colab 交互式 Shell
EOF
}

case "${1:-}" in
  takeover) shift; cmd_takeover "$@" ;;
  up) shift; cmd_up "$@" ;;
  attach) shift; cmd_attach "${1:-}" ;;
  check) cmd_check ;;
  down) cmd_down ;;
  status) cmd_status ;;
  url) cmd_url ;;
  logs) shift; cmd_logs "${1:-80}" ;;
  recover) cmd_recover ;;
  snapshot) cmd_snapshot ;;
  bench) cmd_bench ;;
  watchdog-start) cmd_watchdog_start ;;
  watchdog-stop) cmd_watchdog_stop ;;
  _watchdog-loop) cmd_watchdog_loop ;;
  ssh) cmd_ssh ;;
  -h|--help|"") usage ;;
  *) die "Unknown command: $1 (run './colabctl.sh --help')" ;;
esac
