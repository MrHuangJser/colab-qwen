#!/usr/bin/env python3
"""Hardened Colab GPU/runtime allocation, state-sync, and teardown helper.

Supports two allocation backends cleanly:
  1. Colab Public API v1beta (https://colaboratory.googleapis.com) when
     COLAB_QUOTA_PROJECT is configured — uses async Long-Running Operations
     (POST /v1beta/runtimes + GET /v1/operations/{id}:wait up to ~200s) and
     GET /v1beta/runtimespecs, avoiding the legacy ~30s GFE timeout.
  2. Legacy Tunnel API (https://colab.research.google.com/tun/m/assign) —
     hardened with raw /tun/m/ccu-info preflight, shape allowlist normalization
     (fixing google-colab-cli 0.8.1 HTTP 400 on G4/H100 --high-mem),
     reCAPTCHA prompt (`p: true`) detection, raw HTTP 200 `outcome` parsing
     (avoiding Pydantic ValidationError crashes on outcome 1/2/5), fail-fast
     circuit breakers, jittered backoff, POST budget caps, and strict orphan
     reconciliation (same-nbh GET + pre-endpoint diff with accelerator check).

All human-readable diagnostics go to stderr; stdout emits only a single
machine-readable JSON line (or `STATE=...` for `check-state`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urljoin

import requests

# ---------------------------------------------------------------------------
# Protocol Constants (verified against google-colab-cli PR #260/#345/#368 and
# googlecolab/colab-vscode v1 + v2 ColaboratoryApi.ts)
# ---------------------------------------------------------------------------

COLAB_DOMAIN = "https://colab.research.google.com"
COLAB_PUBLIC_API = "https://colaboratory.googleapis.com"
TUN_ENDPOINT = "/tun/m"
XSSI_PREFIX = ")]}'\n"
CLIENT_AGENT_VALUE = "colab-cli"

# Accelerators that offer a distinct high-RAM shape (`shape=hm` / SHAPE_HIGHMEM).
# All other accelerators (G4, H100, L4, V5E1, V6E1) are single-shape and reject
# `shape=hm` on /tun/m/assign with HTTP 400 (PR #345).
HIGH_MEM_MACHINES = frozenset({"NONE", "T4", "A100"})
GPU_ACCELERATORS = frozenset({"T4", "L4", "G4", "A100", "H100"})
TPU_ACCELERATORS = frozenset({"V5E1", "V6E1"})
PAID_ONLY_ACCELERATORS = frozenset({"G4", "A100", "H100", "L4", "V5E1", "V6E1"})

# Legacy /tun/m/assign PostAssignmentResponse `outcome` enum values
OUTCOME_UNDEFINED = 0
OUTCOME_QUOTA_DENIED_REQUESTED_VARIANTS = 1
OUTCOME_QUOTA_EXCEEDED_USAGE_TIME = 2
OUTCOME_SUCCESS = 4
OUTCOME_DENYLISTED = 5

# Public API v1beta enums
PUBLIC_VARIANT_TO_INTERNAL = {
    "VARIANT_CPU": "DEFAULT",
    "VARIANT_UNSPECIFIED": "DEFAULT",
    "VARIANT_GPU": "GPU",
    "VARIANT_TPU": "TPU",
}
INTERNAL_TO_PUBLIC_VARIANT = {
    "DEFAULT": "VARIANT_CPU",
    "GPU": "VARIANT_GPU",
    "TPU": "VARIANT_TPU",
}
PUBLIC_SHAPE_TO_INTERNAL = {
    "SHAPE_HIGHMEM": "HIGH_RAM",
    "SHAPE_STANDARD": "STANDARD",
    "SHAPE_UNSPECIFIED": "STANDARD",
}
INTERNAL_TO_PUBLIC_SHAPE = {
    "HIGH_RAM": "SHAPE_HIGHMEM",
    "STANDARD": "SHAPE_STANDARD",
}

# Tunnel /tun/m/assignments integer enums
TUNNEL_VARIANT_INT_TO_NAME = {0: "DEFAULT", 1: "GPU", 2: "TPU"}
TUNNEL_SHAPE_INT_TO_NAME = {0: "STANDARD", 1: "HIGH_RAM"}

# Structured status codes
STATUS_OK = "OK"
STATUS_REUSED = "REUSED"
STATUS_OUTCOME_DENYLISTED = "OUTCOME_DENYLISTED"
STATUS_OUTCOME_QUOTA_EXCEEDED = "OUTCOME_QUOTA_EXCEEDED"
STATUS_OUTCOME_VARIANT_DENIED = "OUTCOME_VARIANT_DENIED"
STATUS_RECAPTCHA_REQUIRED = "RECAPTCHA_REQUIRED"
STATUS_TOO_MANY_ASSIGNMENTS = "TOO_MANY_ASSIGNMENTS"
STATUS_AUTH_ERROR = "AUTH_ERROR"
STATUS_BAD_REQUEST = "BAD_REQUEST"
STATUS_INELIGIBLE = "INELIGIBLE"
STATUS_INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"
STATUS_TRANSIENT_503 = "TRANSIENT_503"
STATUS_TRANSIENT_UNAVAILABLE = "TRANSIENT_UNAVAILABLE"
STATUS_READ_TIMEOUT = "READ_TIMEOUT"
STATUS_NETWORK_ERROR = "NETWORK_ERROR"
STATUS_POST_BUDGET_EXCEEDED = "POST_BUDGET_EXCEEDED"
STATUS_NO_ELIGIBLE_CANDIDATES = "NO_ELIGIBLE_CANDIDATES"
STATUS_EXHAUSTED = "EXHAUSTED"

HARD_ABORT_STATUSES = frozenset(
    {
        STATUS_OUTCOME_DENYLISTED,
        STATUS_OUTCOME_QUOTA_EXCEEDED,
        STATUS_TOO_MANY_ASSIGNMENTS,
        STATUS_AUTH_ERROR,
        STATUS_RECAPTCHA_REQUIRED,
        STATUS_INSUFFICIENT_BALANCE,
        STATUS_POST_BUDGET_EXCEEDED,
    }
)
DROP_CANDIDATE_STATUSES = frozenset(
    {
        STATUS_OUTCOME_VARIANT_DENIED,
        STATUS_BAD_REQUEST,
        STATUS_INELIGIBLE,
    }
)
RECONCILABLE_STATUSES = frozenset(
    {
        STATUS_TRANSIENT_503,
        STATUS_READ_TIMEOUT,
    }
)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateSpec:
    raw: str
    variant: str  # DEFAULT | GPU | TPU
    accelerator: str  # NONE | T4 | L4 | G4 | A100 | H100 | V5E1 | V6E1
    shape: str  # STANDARD | HIGH_RAM
    normalized_note: str = ""

    @property
    def label(self) -> str:
        hw = "CPU" if self.accelerator == "NONE" else self.accelerator
        return f"{hw} (High-RAM)" if self.shape == "HIGH_RAM" else hw

    @property
    def spec_key(self) -> str:
        suffix = "hm" if self.shape == "HIGH_RAM" else "std"
        return f"{self.accelerator}:{suffix}"

    @property
    def requires_paid(self) -> bool:
        return self.accelerator in PAID_ONLY_ACCELERATORS or self.shape == "HIGH_RAM"


@dataclass
class ServerAssignment:
    endpoint: str
    url: str
    token: str
    token_expires_at: Optional[datetime]
    variant: str  # DEFAULT | GPU | TPU
    accelerator: str  # NONE | T4 | L4 | G4 | A100 | H100 | V5E1 | V6E1
    machine_shape: str  # STANDARD | HIGH_RAM
    runtime_name: str = ""  # Public API "runtimes/r-..." if known


@dataclass
class AttemptOutcome:
    status: str
    assignment: Optional[ServerAssignment] = None
    detail: str = ""
    elapsed_sec: float = 0.0
    gfe_30s_503: bool = False
    reconciled: bool = False


@dataclass
class AllocResult:
    ok: bool
    status: str
    endpoint: str = ""
    runtime_name: str = ""
    accelerator: str = ""
    variant: str = ""
    machine_shape: str = ""
    reused: bool = False
    reconciled: bool = False
    api_mode: str = "tunnel"
    total_posts: int = 0
    detail: str = ""


@dataclass
class PreflightInfo:
    api_mode: str  # "public" | "tunnel"
    balance: Optional[float] = None
    assignments_count: Optional[int] = None
    eligible_gpus: Optional[Set[str]] = None
    ineligible_gpus: Set[str] = field(default_factory=set)
    eligible_tpus: Optional[Set[str]] = None
    ineligible_tpus: Set[str] = field(default_factory=set)
    # Public API authoritative specs: set of (variant, accelerator, shape)
    public_eligible_specs: Optional[Set[Tuple[str, str, str]]] = None
    public_ineligible_specs: Set[Tuple[str, str, str]] = field(default_factory=set)
    active_assignments: List[ServerAssignment] = field(default_factory=list)
    auth_error: str = ""


# ---------------------------------------------------------------------------
# Pure Helpers
# ---------------------------------------------------------------------------


def log_err(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    sys.stderr.write(f"[colabctl {ts}] [alloc] {msg}\n")
    sys.stderr.flush()


def uuid_to_web_safe_base64(uuid_val: uuid.UUID) -> str:
    uuid_str = str(uuid_val)
    transformed = uuid_str.replace("-", "_")
    padding = "." * (44 - len(uuid_str))
    return transformed + padding


def normalize_proxy_url(url: Any) -> str:
    return url.rstrip("/") if isinstance(url, str) else ""


def strip_xssi_prefix(text: str) -> str:
    if text.startswith(XSSI_PREFIX):
        return text[len(XSSI_PREFIX) :]
    return text


def parse_json_safe(text: Optional[str]) -> Dict[str, Any]:
    if not text:
        return {}
    cleaned = strip_xssi_prefix(text).strip()
    if not cleaned:
        return {}
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def parse_expire_time(expire_time: Optional[str], ttl_seconds: Optional[int] = None) -> datetime:
    now = datetime.now(timezone.utc)
    if expire_time:
        try:
            return datetime.fromisoformat(expire_time.replace("Z", "+00:00"))
        except ValueError:
            pass
    sec = ttl_seconds if isinstance(ttl_seconds, (int, float)) and ttl_seconds > 0 else 3600
    return now + timedelta(seconds=int(sec))


def parse_fallback_order(order_str: str) -> List[CandidateSpec]:
    """Parse GPU_FALLBACK_ORDER into deduplicated, shape-normalized specs."""
    specs: List[CandidateSpec] = []
    seen: Set[Tuple[str, str, str]] = set()
    for raw_item in (order_str or "").split(","):
        item = raw_item.strip()
        if not item:
            continue
        if ":" in item:
            acc_raw, shape_raw = item.split(":", 1)
        else:
            acc_raw, shape_raw = item, "std"
        acc = acc_raw.strip().upper()
        if acc == "CPU":
            acc = "NONE"
        shape_token = shape_raw.strip().lower()

        if acc == "NONE":
            variant = "DEFAULT"
        elif acc in GPU_ACCELERATORS:
            variant = "GPU"
        elif acc in TPU_ACCELERATORS:
            variant = "TPU"
        else:
            log_err(f"WARNING: Ignoring unknown accelerator spec '{item}'.")
            continue

        if shape_token in ("hm", "high", "highmem", "high_ram", "high-ram"):
            requested_shape = "HIGH_RAM"
        elif shape_token in ("std", "standard", ""):
            requested_shape = "STANDARD"
        else:
            log_err(f"WARNING: Unknown shape '{shape_raw}' in '{item}'; defaulting to std.")
            requested_shape = "STANDARD"

        note = ""
        final_shape = requested_shape
        if requested_shape == "HIGH_RAM" and acc not in HIGH_MEM_MACHINES:
            final_shape = "STANDARD"
            note = (
                f"Normalized '{item}' -> '{acc}:std' "
                f"({acc} is single-shape; sending shape=hm triggers HTTP 400)."
            )
            log_err(f"WARNING: {note}")

        key = (variant, acc, final_shape)
        if key in seen:
            continue
        seen.add(key)
        specs.append(
            CandidateSpec(
                raw=item,
                variant=variant,
                accelerator=acc,
                shape=final_shape,
                normalized_note=note,
            )
        )
    return specs


def assignment_matches_candidate(a: ServerAssignment, cand: CandidateSpec) -> bool:
    """True when an existing assignment satisfies a candidate spec.

    For single-shape accelerators (G4, H100, L4, V5E1, V6E1), any server-reported
    shape matches because the hardware only exists in one physical configuration.
    For dual-shape accelerators (NONE, T4, A100), require an exact shape match.
    """
    if a.variant != cand.variant or a.accelerator != cand.accelerator:
        return False
    if cand.accelerator in HIGH_MEM_MACHINES:
        return a.machine_shape == cand.shape
    return True


def is_service_disabled_403(status_code: Optional[int], body: str) -> bool:
    if status_code != 403:
        return False
    lowered = (body or "").lower()
    markers = (
        "service_disabled",
        "access_not_configured",
        "has not been used in project",
        "is disabled",
        "user_project_denied",
        "requires a quota project",
        "serviceusage",
    )
    return any(m in lowered for m in markers)


def extract_error_message(body: str, fallback: str = "") -> str:
    data = parse_json_safe(body)
    err = data.get("error")
    if isinstance(err, dict):
        msg = err.get("message")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()[:280]
    elif isinstance(err, str) and err.strip():
        return err.strip()[:280]
    msg = data.get("message")
    if isinstance(msg, str) and msg.strip():
        return msg.strip()[:280]
    return fallback[:280]


def normalize_tunnel_variant(val: Any) -> str:
    if isinstance(val, int):
        return TUNNEL_VARIANT_INT_TO_NAME.get(val, "DEFAULT")
    if isinstance(val, str):
        u = val.upper()
        if u in ("DEFAULT", "GPU", "TPU"):
            return u
        return PUBLIC_VARIANT_TO_INTERNAL.get(u, "DEFAULT")
    return "DEFAULT"


def normalize_tunnel_shape(val: Any) -> str:
    if isinstance(val, int):
        return TUNNEL_SHAPE_INT_TO_NAME.get(val, "STANDARD")
    if isinstance(val, str):
        u = val.upper()
        if u in ("HIGH_RAM", "HIGHMEM", "SHAPE_HIGHMEM", "SHAPE_HIGH_MEM", "HM"):
            return "HIGH_RAM"
    return "STANDARD"


def parse_tunnel_assignment_dict(d: Dict[str, Any]) -> Optional[ServerAssignment]:
    ep = d.get("endpoint")
    proxy = d.get("runtimeProxyInfo") or {}
    if not ep or not isinstance(proxy, dict):
        return None
    url = proxy.get("url") or ""
    token = proxy.get("token") or ""
    ttl = proxy.get("tokenExpiresInSeconds")
    acc = str(d.get("accelerator") or "NONE").upper()
    variant = normalize_tunnel_variant(d.get("variant"))
    shape = normalize_tunnel_shape(d.get("machineShape"))
    return ServerAssignment(
        endpoint=str(ep),
        url=str(url),
        token=str(token),
        token_expires_at=parse_expire_time(None, ttl_seconds=ttl),
        variant=variant,
        accelerator=acc,
        machine_shape=shape,
    )


def parse_tunnel_assignment_with_fallback(
    d: Dict[str, Any], cand: CandidateSpec
) -> Optional[ServerAssignment]:
    """Parse tunnel Assignment/PostAssignmentResponse, backfilling omitted hardware fields from cand."""
    parsed = parse_tunnel_assignment_dict(d)
    if parsed is None:
        return None
    if not d.get("accelerator"):
        parsed.accelerator = cand.accelerator
    if "variant" not in d or d.get("variant") is None:
        parsed.variant = cand.variant
    if "machineShape" not in d or d.get("machineShape") is None:
        parsed.machine_shape = cand.shape
    return parsed


def parse_public_runtime_dict(d: Dict[str, Any]) -> Optional[ServerAssignment]:
    name = str(d.get("name") or "")
    conn = d.get("connectionInfo") or {}
    spec = d.get("runtimeSpec") or {}
    if not isinstance(conn, dict) or not conn.get("url") or not conn.get("token"):
        return None
    endpoint = str(conn.get("endpoint") or "")
    if not endpoint and name:
        endpoint = name.removeprefix("runtimes/")
    variant = PUBLIC_VARIANT_TO_INTERNAL.get(str(spec.get("variant") or ""), "DEFAULT")
    acc = str(spec.get("accelerator") or "NONE").upper()
    shape = PUBLIC_SHAPE_TO_INTERNAL.get(str(spec.get("shape") or ""), "STANDARD")
    return ServerAssignment(
        endpoint=endpoint,
        url=str(conn.get("url")),
        token=str(conn.get("token")),
        token_expires_at=parse_expire_time(conn.get("expireTime")),
        variant=variant,
        accelerator=acc,
        machine_shape=shape,
        runtime_name=name,
    )


def classify_public_operation_error(
    error_obj: Dict[str, Any], accelerator: str
) -> Tuple[str, str]:
    """Map Public API Operation.error (google.rpc.Status + ErrorInfo) to status."""
    code = error_obj.get("code")
    msg = str(error_obj.get("message") or "Runtime creation failed")
    details = error_obj.get("details") or []

    reason = ""
    if isinstance(details, list):
        for item in details:
            if isinstance(item, dict) and isinstance(item.get("reason"), str):
                reason = item["reason"]
                break

    if reason == "TOO_MANY_ACTIVE_RUNTIMES":
        return STATUS_TOO_MANY_ASSIGNMENTS, msg
    if reason == "DENYLISTED":
        return STATUS_OUTCOME_DENYLISTED, msg
    if reason == "QUOTA_EXCEEDED_USAGE_TIME":
        return STATUS_OUTCOME_QUOTA_EXCEEDED, msg
    if reason == "QUOTA_DENIED_REQUESTED_VARIANTS":
        return STATUS_OUTCOME_VARIANT_DENIED, msg

    # gRPC Status codes: 3=INVALID_ARGUMENT, 4=DEADLINE_EXCEEDED,
    # 7=PERMISSION_DENIED, 8=RESOURCE_EXHAUSTED, 9=FAILED_PRECONDITION,
    # 14=UNAVAILABLE, 16=UNAUTHENTICATED
    if code == 9:
        if "too many" in msg.lower():
            return STATUS_TOO_MANY_ASSIGNMENTS, msg
        if accelerator and accelerator != "NONE":
            return STATUS_TRANSIENT_UNAVAILABLE, f"{msg} (reason={reason or 'FAILED_PRECONDITION'})"
        return STATUS_TOO_MANY_ASSIGNMENTS, msg
    if code == 3:
        return STATUS_BAD_REQUEST, msg
    if code in (7, 16):
        return STATUS_AUTH_ERROR, msg
    if code == 8:
        if "quota" in msg.lower() or "usage" in msg.lower():
            return STATUS_OUTCOME_QUOTA_EXCEEDED, msg
        return STATUS_TRANSIENT_UNAVAILABLE, msg
    if code in (4, 14):
        return STATUS_TRANSIENT_503, msg
    return STATUS_TRANSIENT_UNAVAILABLE, f"gRPC code={code} reason={reason}: {msg}"


# ---------------------------------------------------------------------------
# Core Allocator Engine (100% injectable for isolated unit testing)
# ---------------------------------------------------------------------------


class ColabAllocator:
    def __init__(
        self,
        *,
        tunnel_session: Any,
        public_session: Any = None,
        quota_project: str = "",
        store: Any = None,
        history: Any = None,
        colab_domain: str = COLAB_DOMAIN,
        colab_public_api: str = COLAB_PUBLIC_API,
        request_timeout: float = 180.0,
        assign_retries: int = 0,
        reconcile_delay_sec: float = 4.0,
        public_wait_timeout_sec: int = 30,
        public_max_wait_polls: int = 7,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[int, int], int] = random.randint,
        uuid_fn: Callable[[], uuid.UUID] = uuid.uuid4,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tunnel_session = tunnel_session
        self.public_session = public_session
        self.quota_project = (quota_project or "").strip()
        self.store = store
        self.history = history
        self.colab_domain = colab_domain.rstrip("/")
        self.colab_public_api = colab_public_api.rstrip("/")
        self.request_timeout = max(30.0, float(request_timeout))
        self.assign_retries = max(0, int(assign_retries))
        self.reconcile_delay_sec = max(0.0, float(reconcile_delay_sec))
        self.public_wait_timeout_sec = max(10, int(public_wait_timeout_sec))
        self.public_max_wait_polls = max(1, int(public_max_wait_polls))
        self.sleep_fn = sleep_fn
        self.jitter_fn = jitter_fn
        self.uuid_fn = uuid_fn
        self.monotonic_fn = monotonic_fn

    # -- Low-level HTTP helpers ---------------------------------------------

    def _tunnel_headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs = {
            "Accept": "application/json",
            "X-Colab-Client-Agent": CLIENT_AGENT_VALUE,
        }
        if extra:
            hdrs.update(extra)
        return hdrs

    def _public_headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs = {
            "Accept": "application/json",
            "X-Colab-Client-Agent": CLIENT_AGENT_VALUE,
        }
        if self.quota_project:
            hdrs["x-goog-user-project"] = self.quota_project
        if extra:
            hdrs.update(extra)
        return hdrs

    def _tunnel_request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, str]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        data: Optional[bytes] = None,
    ) -> Any:
        url = urljoin(self.colab_domain + "/", path.lstrip("/"))
        q = dict(params or {})
        q["authuser"] = "0"
        kwargs: Dict[str, Any] = {
            "params": q,
            "headers": self._tunnel_headers(headers),
            "timeout": timeout if timeout is not None else self.request_timeout,
        }
        if method.upper() == "POST":
            kwargs["data"] = data if data is not None else b"{}"
        return self.tunnel_session.request(method, url, **kwargs)

    def _public_request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        session = self.public_session or self.tunnel_session
        url = urljoin(self.colab_public_api + "/", path.lstrip("/"))
        kwargs: Dict[str, Any] = {
            "headers": self._public_headers(),
            "timeout": timeout if timeout is not None else self.request_timeout,
        }
        if params:
            kwargs["params"] = params
        if json_body is not None:
            kwargs["json"] = json_body
        return session.request(method, url, **kwargs)

    # -- Listing & cross-API enrichment -------------------------------------

    def list_tunnel_assignments(self) -> Tuple[Optional[List[ServerAssignment]], Optional[int], str]:
        try:
            resp = self._tunnel_request("GET", f"{TUN_ENDPOINT}/assignments", timeout=30.0)
        except Exception as exc:
            return None, None, str(exc)
        status = getattr(resp, "status_code", None)
        body = getattr(resp, "text", "") or ""
        if not getattr(resp, "ok", False):
            return None, status, extract_error_message(body, f"HTTP {status}")
        data = parse_json_safe(body)
        out: List[ServerAssignment] = []
        for item in data.get("assignments") or []:
            if isinstance(item, dict):
                parsed = parse_tunnel_assignment_dict(item)
                if parsed is not None:
                    out.append(parsed)
        return out, status, ""

    def list_public_runtimes(self) -> Tuple[Optional[List[ServerAssignment]], Optional[int], str]:
        if not self.quota_project:
            return None, None, "no quota project"
        try:
            resp = self._public_request("GET", "/v1beta/runtimes", timeout=30.0)
        except Exception as exc:
            return None, None, str(exc)
        status = getattr(resp, "status_code", None)
        body = getattr(resp, "text", "") or ""
        if not getattr(resp, "ok", False):
            return None, status, body or f"HTTP {status}"
        data = parse_json_safe(body)
        out: List[ServerAssignment] = []
        for item in data.get("runtimes") or []:
            if isinstance(item, dict):
                parsed = parse_public_runtime_dict(item)
                if parsed is not None:
                    out.append(parsed)
        return out, status, ""

    def _enrich_public_assignment_endpoint(self, a: ServerAssignment) -> ServerAssignment:
        """Backfill real tunnel endpoint (m-s-...) when Public API omits COLAB_INTERNAL endpoint."""
        if a.endpoint and not a.endpoint.startswith("r-"):
            return a
        norm_url = normalize_proxy_url(a.url)
        if not norm_url:
            return a
        tun_list, _, _ = self.list_tunnel_assignments()
        if tun_list:
            for ta in tun_list:
                if normalize_proxy_url(ta.url) == norm_url and ta.endpoint:
                    a.endpoint = ta.endpoint
                    return a
        return a

    def _merge_assignments(
        self,
        primary: List[ServerAssignment],
        secondary: Optional[List[ServerAssignment]],
    ) -> List[ServerAssignment]:
        """Merge Public API + Tunnel assignment metadata by normalized proxy URL."""
        if not secondary:
            return list(primary)
        by_url: Dict[str, ServerAssignment] = {}
        for item in secondary:
            u = normalize_proxy_url(item.url)
            if u:
                by_url[u] = item
        merged: List[ServerAssignment] = []
        seen_urls: Set[str] = set()
        for item in primary:
            u = normalize_proxy_url(item.url)
            if u:
                seen_urls.add(u)
            peer = by_url.get(u) if u else None
            if peer is not None:
                # Prefer real m-s-... endpoint from tunnel if primary only has r-...
                if (not item.endpoint or item.endpoint.startswith("r-")) and peer.endpoint:
                    item.endpoint = peer.endpoint
                if not item.runtime_name and peer.runtime_name:
                    item.runtime_name = peer.runtime_name
            merged.append(item)
        for item in secondary:
            u = normalize_proxy_url(item.url)
            if u and u in seen_urls:
                continue
            merged.append(item)
        return merged

    # -- Preflight ----------------------------------------------------------

    def _fetch_ccu_info_raw(self) -> Tuple[Optional[Dict[str, Any]], Optional[int], str]:
        try:
            resp = self._tunnel_request("GET", f"{TUN_ENDPOINT}/ccu-info", timeout=30.0)
        except Exception as exc:
            return None, None, str(exc)
        status = getattr(resp, "status_code", None)
        body = getattr(resp, "text", "") or ""
        if not getattr(resp, "ok", False):
            return None, status, extract_error_message(body, f"HTTP {status}")
        return parse_json_safe(body), status, ""

    def preflight(self) -> PreflightInfo:
        """Run read-only preflight against Public API (if configured) and/or Tunnel API."""
        use_public = bool(self.quota_project)
        public_specs_eligible: Optional[Set[Tuple[str, str, str]]] = None
        public_specs_ineligible: Set[Tuple[str, str, str]] = set()
        public_runtimes: Optional[List[ServerAssignment]] = None

        if use_public:
            try:
                spec_resp = self._public_request("GET", "/v1beta/runtimespecs", timeout=30.0)
                st = getattr(spec_resp, "status_code", None)
                body = getattr(spec_resp, "text", "") or ""
                if st == 401:
                    return PreflightInfo(
                        api_mode="public",
                        auth_error=f"Public API authentication failed (HTTP 401): {extract_error_message(body)}",
                    )
                if is_service_disabled_403(st, body):
                    log_err(
                        f"WARNING: Colab Public API returned HTTP 403 on project '{self.quota_project}'. "
                        f"Enable it once (free, no GCP billing required): "
                        f"gcloud services enable colaboratory.googleapis.com --project={self.quota_project}"
                    )
                    log_err("Falling back cleanly to hardened legacy tunnel API (/tun/m/assign) for this run.")
                    use_public = False
                elif st == 403:
                    return PreflightInfo(
                        api_mode="public",
                        auth_error=f"Public API permission denied (HTTP 403): {extract_error_message(body)}",
                    )
                elif getattr(spec_resp, "ok", False):
                    spec_data = parse_json_safe(body)
                    public_specs_eligible = set()
                    for entry in spec_data.get("runtimeSpecs") or []:
                        if not isinstance(entry, dict):
                            continue
                        key = entry.get("key") or {}
                        v = PUBLIC_VARIANT_TO_INTERNAL.get(str(key.get("variant") or ""), "DEFAULT")
                        a = str(key.get("accelerator") or "NONE").upper()
                        s = PUBLIC_SHAPE_TO_INTERNAL.get(str(key.get("shape") or ""), "STANDARD")
                        if entry.get("eligible") is True:
                            public_specs_eligible.add((v, a, s))
                        else:
                            public_specs_ineligible.add((v, a, s))
                else:
                    log_err(
                        f"WARNING: GET /v1beta/runtimespecs returned HTTP {st}; continuing Public API without spec filter."
                    )
            except Exception as exc:
                log_err(f"WARNING: Public API runtimespecs probe failed ({exc}); falling back to tunnel API.")
                use_public = False

        if use_public:
            pub_list, pub_st, pub_err = self.list_public_runtimes()
            if pub_st == 401:
                return PreflightInfo(
                    api_mode="public",
                    auth_error=f"Public API authentication failed (HTTP 401): {extract_error_message(pub_err)}",
                )
            if is_service_disabled_403(pub_st, pub_err):
                log_err(
                    f"WARNING: GET /v1beta/runtimes returned HTTP 403 on project '{self.quota_project}'. "
                    f"Run: gcloud services enable colaboratory.googleapis.com --project={self.quota_project}"
                )
                log_err("Falling back cleanly to hardened legacy tunnel API (/tun/m/assign) for this run.")
                use_public = False
            elif pub_st == 403:
                return PreflightInfo(
                    api_mode="public",
                    auth_error=f"Public API permission denied (HTTP 403): {extract_error_message(pub_err)}",
                )
            elif pub_list is not None:
                public_runtimes = pub_list

        # Query tunnel ccu-info & assignments (authoritative in tunnel mode, best-effort in public mode)
        ccu_data, ccu_st, ccu_err = self._fetch_ccu_info_raw()
        if not use_public and ccu_st in (401, 403):
            return PreflightInfo(
                api_mode="tunnel",
                auth_error=f"Colab tunnel authentication failed (HTTP {ccu_st}): {ccu_err}. Run 'colab whoami' or re-authenticate.",
            )

        info = PreflightInfo(
            api_mode="public" if use_public else "tunnel",
            public_eligible_specs=public_specs_eligible if use_public else None,
            public_ineligible_specs=public_specs_ineligible if use_public else set(),
        )

        if isinstance(ccu_data, dict) and ccu_data:
            bal = ccu_data.get("currentBalance")
            if isinstance(bal, (int, float)):
                info.balance = float(bal)
            ac = ccu_data.get("assignmentsCount")
            if isinstance(ac, int):
                info.assignments_count = ac
            eg = ccu_data.get("eligibleGpus")
            if isinstance(eg, list):
                info.eligible_gpus = {str(x).upper() for x in eg}
            ig = ccu_data.get("ineligibleGpus")
            if isinstance(ig, list):
                info.ineligible_gpus = {str(x).upper() for x in ig}
            et = ccu_data.get("eligibleTpus")
            if isinstance(et, list):
                info.eligible_tpus = {str(x).upper() for x in et}
            it = ccu_data.get("ineligibleTpus")
            if isinstance(it, list):
                info.ineligible_tpus = {str(x).upper() for x in it}

        tun_list, tun_st, tun_err = self.list_tunnel_assignments()
        if not use_public and tun_st in (401, 403):
            return PreflightInfo(
                api_mode="tunnel",
                auth_error=f"Colab tunnel list_assignments failed (HTTP {tun_st}): {tun_err}",
            )

        if use_public:
            info.active_assignments = self._merge_assignments(public_runtimes or [], tun_list)
        else:
            info.active_assignments = tun_list or []

        return info

    def filter_eligible_candidates(
        self, candidates: Sequence[CandidateSpec], info: PreflightInfo
    ) -> List[CandidateSpec]:
        kept: List[CandidateSpec] = []
        for cand in candidates:
            if info.balance is not None and info.balance <= 0 and cand.requires_paid:
                log_err(
                    f"Skipping {cand.label} ({cand.spec_key}): compute unit balance is {info.balance:.2f} CU."
                )
                continue
            if info.api_mode == "public" and info.public_eligible_specs is not None:
                # For single-shape accelerators, allow matching any eligible shape on that accelerator
                exact_ok = (cand.variant, cand.accelerator, cand.shape) in info.public_eligible_specs
                single_shape_ok = (
                    cand.accelerator not in HIGH_MEM_MACHINES
                    and any(
                        v == cand.variant and a == cand.accelerator
                        for (v, a, _s) in info.public_eligible_specs
                    )
                )
                if not exact_ok and not single_shape_ok:
                    log_err(
                        f"Skipping {cand.label} ({cand.spec_key}): not eligible in Public API runtimespecs."
                    )
                    continue
            else:
                if cand.variant == "GPU":
                    if cand.accelerator in info.ineligible_gpus:
                        log_err(f"Skipping {cand.label}: listed in ccu-info ineligibleGpus.")
                        continue
                    if info.eligible_gpus is not None and cand.accelerator not in info.eligible_gpus:
                        log_err(
                            f"Skipping {cand.label}: not in ccu-info eligibleGpus ({sorted(info.eligible_gpus)})."
                        )
                        continue
                elif cand.variant == "TPU":
                    if cand.accelerator in info.ineligible_tpus:
                        log_err(f"Skipping {cand.label}: listed in ccu-info ineligibleTpus.")
                        continue
                    if info.eligible_tpus is not None and cand.accelerator not in info.eligible_tpus:
                        log_err(
                            f"Skipping {cand.label}: not in ccu-info eligibleTpus ({sorted(info.eligible_tpus)})."
                        )
                        continue
            kept.append(cand)
        return kept

    # -- Persistence into colab-cli StateStore ------------------------------

    def save_session(self, session_name: str, a: ServerAssignment, *, via: str) -> None:
        if self.store is None:
            return
        from colab_cli.state import SessionState

        prev = self.store.get(session_name)
        keep_kernel = prev.kernel_id if (prev and prev.endpoint == a.endpoint) else None
        keep_session = prev.session_id if (prev and prev.endpoint == a.endpoint) else None
        s = SessionState(
            name=session_name,
            token=a.token,
            url=a.url,
            endpoint=a.endpoint,
            token_expires_at=a.token_expires_at,
            variant=a.variant,
            accelerator=a.accelerator,
            machine_shape=a.machine_shape,
            kernel_id=keep_kernel,
            session_id=keep_session,
        )
        self.store.add(s)
        if self.history is not None:
            try:
                self.history.log_event(
                    session_name,
                    "session_created",
                    {
                        "endpoint": a.endpoint,
                        "variant": a.variant,
                        "accelerator": a.accelerator,
                        "machine_shape": a.machine_shape,
                        "via": via,
                    },
                )
            except Exception:
                pass

    # -- Tunnel API single-candidate attempt --------------------------------

    def _build_tunnel_assign_params(
        self, nbh_uuid: uuid.UUID, cand: CandidateSpec
    ) -> Dict[str, str]:
        params = {
            "nbh": uuid_to_web_safe_base64(nbh_uuid),
            "variant": cand.variant,
            "accelerator": cand.accelerator,
        }
        if cand.shape == "HIGH_RAM" and cand.accelerator in HIGH_MEM_MACHINES:
            params["shape"] = "hm"
        return params

    def _reconcile_tunnel_orphan(
        self,
        nbh_uuid: uuid.UUID,
        cand: CandidateSpec,
        pre_endpoints: Set[str],
    ) -> Optional[ServerAssignment]:
        if self.reconcile_delay_sec > 0:
            self.sleep_fn(self.reconcile_delay_sec)

        # 1. Exact same-nbh reconciliation GET
        params = self._build_tunnel_assign_params(nbh_uuid, cand)
        try:
            resp = self._tunnel_request("GET", f"{TUN_ENDPOINT}/assign", params=params, timeout=30.0)
            if getattr(resp, "ok", False):
                data = parse_json_safe(getattr(resp, "text", ""))
                if data.get("endpoint") and isinstance(data.get("runtimeProxyInfo"), dict):
                    parsed = parse_tunnel_assignment_with_fallback(data, cand)
                    if parsed is not None:
                        return parsed
        except Exception as exc:
            log_err(f"Same-nbh reconciliation GET failed ({exc}); checking assignment diff...")

        # 2. Strict diff against pre_endpoints matching requested candidate spec
        post_list, _, _ = self.list_tunnel_assignments()
        if post_list:
            for a in post_list:
                if a.endpoint in pre_endpoints:
                    continue
                if assignment_matches_candidate(a, cand):
                    return a
        return None

    def _assign_tunnel_candidate(
        self,
        cand: CandidateSpec,
        pre_endpoints: Set[str],
        post_budget_left: int,
    ) -> Tuple[AttemptOutcome, int]:
        """Attempt allocating one candidate via /tun/m/assign. Returns (outcome, posts_used)."""
        nbh_uuid = self.uuid_fn()
        params = self._build_tunnel_assign_params(nbh_uuid, cand)
        posts_used = 0

        # Step 1: Preflight GET /tun/m/assign
        try:
            get_resp = self._tunnel_request("GET", f"{TUN_ENDPOINT}/assign", params=params, timeout=30.0)
        except requests.exceptions.ReadTimeout:
            return AttemptOutcome(status=STATUS_READ_TIMEOUT, detail="GET /tun/m/assign timed out"), 0
        except Exception as exc:
            return AttemptOutcome(status=STATUS_NETWORK_ERROR, detail=f"GET /tun/m/assign error: {exc}"), 0

        g_status = getattr(get_resp, "status_code", None)
        g_body = getattr(get_resp, "text", "") or ""
        if not getattr(get_resp, "ok", False):
            if g_status in (401, 403):
                return AttemptOutcome(status=STATUS_AUTH_ERROR, detail=f"GET HTTP {g_status}: {extract_error_message(g_body)}"), 0
            if g_status == 412:
                return AttemptOutcome(status=STATUS_TOO_MANY_ASSIGNMENTS, detail=f"GET HTTP 412: {extract_error_message(g_body)}"), 0
            if g_status == 400:
                return AttemptOutcome(status=STATUS_BAD_REQUEST, detail=f"GET HTTP 400: {extract_error_message(g_body)}"), 0
            if g_status in (502, 503, 504):
                return AttemptOutcome(status=STATUS_TRANSIENT_503, detail=f"GET HTTP {g_status}"), 0
            return AttemptOutcome(status=STATUS_NETWORK_ERROR, detail=f"GET HTTP {g_status}: {extract_error_message(g_body)}"), 0

        g_data = parse_json_safe(g_body)
        if g_data.get("endpoint") and isinstance(g_data.get("runtimeProxyInfo"), dict):
            parsed = parse_tunnel_assignment_with_fallback(g_data, cand)
            if parsed is not None:
                return AttemptOutcome(status=STATUS_OK, assignment=parsed), 0

        # Critical Web UI vs CLI gate: check shouldPromptRecaptcha (`p: true`)
        if g_data.get("p") is True:
            return (
                AttemptOutcome(
                    status=STATUS_RECAPTCHA_REQUIRED,
                    detail="Colab backend flagged p=true (browser reCAPTCHA verification required; headless CLI cannot solve CAPTCHA).",
                ),
                0,
            )

        xsrf_token = g_data.get("token")
        if not xsrf_token:
            return AttemptOutcome(status=STATUS_NETWORK_ERROR, detail="GET /tun/m/assign did not return XSRF token"), 0

        # Step 2: POST /tun/m/assign (bounded by assign_retries and post_budget_left)
        max_attempts = min(self.assign_retries + 1, max(1, post_budget_left))
        last_outcome = AttemptOutcome(status=STATUS_TRANSIENT_503, detail="No POST attempted")
        for attempt in range(max_attempts):
            if posts_used >= post_budget_left:
                return AttemptOutcome(status=STATUS_POST_BUDGET_EXCEEDED, detail="Reached MAX_ASSIGN_POSTS budget"), posts_used
            t0 = self.monotonic_fn()
            posts_used += 1
            try:
                post_resp = self._tunnel_request(
                    "POST",
                    f"{TUN_ENDPOINT}/assign",
                    params=params,
                    headers={"X-Goog-Colab-Token": str(xsrf_token)},
                    timeout=self.request_timeout,
                )
            except requests.exceptions.ReadTimeout:
                elapsed = self.monotonic_fn() - t0
                last_outcome = AttemptOutcome(
                    status=STATUS_READ_TIMEOUT,
                    elapsed_sec=elapsed,
                    detail=f"POST /tun/m/assign ReadTimeout after {elapsed:.1f}s",
                )
            except Exception as exc:
                elapsed = self.monotonic_fn() - t0
                return (
                    AttemptOutcome(
                        status=STATUS_NETWORK_ERROR,
                        elapsed_sec=elapsed,
                        detail=f"POST /tun/m/assign network error: {exc}",
                    ),
                    posts_used,
                )
            else:
                elapsed = self.monotonic_fn() - t0
                p_status = getattr(post_resp, "status_code", None)
                p_body = getattr(post_resp, "text", "") or ""
                if getattr(post_resp, "ok", False):
                    p_data = parse_json_safe(p_body)
                    outcome_code = p_data.get("outcome")
                    if outcome_code in (OUTCOME_DENYLISTED, "DENYLISTED"):
                        return (
                            AttemptOutcome(
                                status=STATUS_OUTCOME_DENYLISTED,
                                elapsed_sec=elapsed,
                                detail="Colab returned outcome=5 (DENYLISTED: account restricted due to suspected abusive activity).",
                            ),
                            posts_used,
                        )
                    if outcome_code in (OUTCOME_QUOTA_EXCEEDED_USAGE_TIME, "QUOTA_EXCEEDED_USAGE_TIME"):
                        return (
                            AttemptOutcome(
                                status=STATUS_OUTCOME_QUOTA_EXCEEDED,
                                elapsed_sec=elapsed,
                                detail="Colab returned outcome=2 (QUOTA_EXCEEDED_USAGE_TIME: insufficient usage quota).",
                            ),
                            posts_used,
                        )
                    if outcome_code in (OUTCOME_QUOTA_DENIED_REQUESTED_VARIANTS, "QUOTA_DENIED_REQUESTED_VARIANTS"):
                        return (
                            AttemptOutcome(
                                status=STATUS_OUTCOME_VARIANT_DENIED,
                                elapsed_sec=elapsed,
                                detail=f"Colab returned outcome=1 (QUOTA_DENIED_REQUESTED_VARIANTS) for {cand.label}.",
                            ),
                            posts_used,
                        )

                    parsed = parse_tunnel_assignment_with_fallback(p_data, cand)
                    if parsed is not None:
                        return AttemptOutcome(status=STATUS_OK, assignment=parsed, elapsed_sec=elapsed), posts_used
                    return (
                        AttemptOutcome(
                            status=STATUS_TRANSIENT_UNAVAILABLE,
                            elapsed_sec=elapsed,
                            detail=f"HTTP 200 assign response missing endpoint/proxy info (outcome={outcome_code}).",
                        ),
                        posts_used,
                    )

                # Non-2xx HTTP status
                if p_status == 412:
                    return (
                        AttemptOutcome(
                            status=STATUS_TOO_MANY_ASSIGNMENTS,
                            elapsed_sec=elapsed,
                            detail=f"HTTP 412 Precondition Failed: too many active Colab runtimes ({extract_error_message(p_body)}).",
                        ),
                        posts_used,
                    )
                if p_status in (401, 403):
                    return (
                        AttemptOutcome(
                            status=STATUS_AUTH_ERROR,
                            elapsed_sec=elapsed,
                            detail=f"HTTP {p_status}: {extract_error_message(p_body)}",
                        ),
                        posts_used,
                    )
                if p_status == 400:
                    return (
                        AttemptOutcome(
                            status=STATUS_BAD_REQUEST,
                            elapsed_sec=elapsed,
                            detail=f"HTTP 400: backend rejected {cand.spec_key} ({extract_error_message(p_body)}).",
                        ),
                        posts_used,
                    )
                if p_status in (502, 503, 504):
                    is_gfe_30s = p_status == 503 and (27.0 <= elapsed <= 35.0)
                    last_outcome = AttemptOutcome(
                        status=STATUS_TRANSIENT_503,
                        elapsed_sec=elapsed,
                        gfe_30s_503=is_gfe_30s,
                        detail=f"POST /tun/m/assign HTTP {p_status} after {elapsed:.1f}s"
                        + (" (matches ~30s GFE frontend timeout)" if is_gfe_30s else ""),
                    )
                else:
                    return (
                        AttemptOutcome(
                            status=STATUS_NETWORK_ERROR,
                            elapsed_sec=elapsed,
                            detail=f"POST /tun/m/assign HTTP {p_status}: {extract_error_message(p_body)}",
                        ),
                        posts_used,
                    )

            # Safe orphan reconciliation on 503 / ReadTimeout before retrying or giving up
            reconciled = self._reconcile_tunnel_orphan(nbh_uuid, cand, pre_endpoints)
            if reconciled is not None:
                log_err(
                    f"Reconciled asynchronously created assignment '{reconciled.endpoint}' "
                    f"({reconciled.accelerator}/{reconciled.machine_shape}) after {last_outcome.status}!"
                )
                return (
                    AttemptOutcome(
                        status=STATUS_OK,
                        assignment=reconciled,
                        elapsed_sec=last_outcome.elapsed_sec,
                        reconciled=True,
                    ),
                    posts_used,
                )

            if attempt + 1 < max_attempts:
                retry_sleep = 15.0 * (2**attempt) + self.jitter_fn(0, 5)
                log_err(f"{cand.label}: {last_outcome.detail}; inner retry in {retry_sleep:.0f}s...")
                self.sleep_fn(retry_sleep)
                # Refresh XSRF token with the SAME nbh before re-POSTing
                try:
                    ref_resp = self._tunnel_request("GET", f"{TUN_ENDPOINT}/assign", params=params, timeout=30.0)
                    if getattr(ref_resp, "ok", False):
                        ref_data = parse_json_safe(getattr(ref_resp, "text", ""))
                        if ref_data.get("endpoint") and isinstance(ref_data.get("runtimeProxyInfo"), dict):
                            parsed = parse_tunnel_assignment_with_fallback(ref_data, cand)
                            if parsed is not None:
                                return AttemptOutcome(status=STATUS_OK, assignment=parsed, reconciled=True), posts_used
                        if ref_data.get("p") is True:
                            return (
                                AttemptOutcome(
                                    status=STATUS_RECAPTCHA_REQUIRED,
                                    detail="Colab backend flagged p=true on token refresh (browser reCAPTCHA required).",
                                ),
                                posts_used,
                            )
                        xsrf_token = ref_data.get("token") or xsrf_token
                except Exception:
                    pass

        return last_outcome, posts_used

    # -- Public API v1beta single-candidate attempt -------------------------

    def _get_public_runtime(self, runtime_name: str) -> Optional[ServerAssignment]:
        target = runtime_name if runtime_name.startswith("runtimes/") else f"runtimes/{runtime_name}"
        try:
            resp = self._public_request("GET", f"/v1beta/{target}", timeout=30.0)
            if getattr(resp, "ok", False):
                parsed = parse_public_runtime_dict(parse_json_safe(getattr(resp, "text", "")))
                if parsed is not None:
                    return self._enrich_public_assignment_endpoint(parsed)
        except Exception:
            pass
        return None

    def _assign_public_candidate(
        self,
        cand: CandidateSpec,
        pre_endpoints: Set[str],
        post_budget_left: int,
    ) -> Tuple[AttemptOutcome, int]:
        if post_budget_left <= 0:
            return AttemptOutcome(status=STATUS_POST_BUDGET_EXCEEDED, detail="Reached MAX_ASSIGN_POSTS budget"), 0

        runtime_id = f"r-{self.uuid_fn()}"
        request_id = str(self.uuid_fn())
        pub_variant = INTERNAL_TO_PUBLIC_VARIANT.get(cand.variant, "VARIANT_CPU")
        pub_shape = INTERNAL_TO_PUBLIC_SHAPE.get(cand.shape, "SHAPE_STANDARD")

        t0 = self.monotonic_fn()
        posts_used = 1
        try:
            resp = self._public_request(
                "POST",
                "/v1beta/runtimes",
                params={"runtimeId": runtime_id, "requestId": request_id},
                json_body={
                    "runtimeSpec": {
                        "variant": pub_variant,
                        "accelerator": cand.accelerator,
                        "shape": pub_shape,
                    }
                },
                timeout=self.request_timeout,
            )
        except requests.exceptions.ReadTimeout:
            elapsed = self.monotonic_fn() - t0
            recovered = self._get_public_runtime(f"runtimes/{runtime_id}")
            if recovered is not None:
                return AttemptOutcome(status=STATUS_OK, assignment=recovered, elapsed_sec=elapsed, reconciled=True), posts_used
            return AttemptOutcome(status=STATUS_READ_TIMEOUT, elapsed_sec=elapsed, detail="POST /v1beta/runtimes ReadTimeout"), posts_used
        except Exception as exc:
            return AttemptOutcome(status=STATUS_NETWORK_ERROR, detail=f"POST /v1beta/runtimes error: {exc}"), posts_used

        st = getattr(resp, "status_code", None)
        body = getattr(resp, "text", "") or ""
        elapsed = self.monotonic_fn() - t0
        if not getattr(resp, "ok", False):
            if st in (401, 403):
                hint = ""
                if is_service_disabled_403(st, body):
                    hint = f" Run: gcloud services enable colaboratory.googleapis.com --project={self.quota_project}"
                return AttemptOutcome(status=STATUS_AUTH_ERROR, elapsed_sec=elapsed, detail=f"Public API HTTP {st}: {extract_error_message(body)}{hint}"), posts_used
            if st == 412:
                return AttemptOutcome(status=STATUS_TOO_MANY_ASSIGNMENTS, elapsed_sec=elapsed, detail=f"Public API HTTP 412: {extract_error_message(body)}"), posts_used
            if st == 400:
                return AttemptOutcome(status=STATUS_BAD_REQUEST, elapsed_sec=elapsed, detail=f"Public API HTTP 400: {extract_error_message(body)}"), posts_used
            if st == 409:
                recovered = self._get_public_runtime(f"runtimes/{runtime_id}")
                if recovered is not None:
                    return AttemptOutcome(status=STATUS_OK, assignment=recovered, elapsed_sec=elapsed, reconciled=True), posts_used
            if st in (502, 503, 504):
                if self.reconcile_delay_sec > 0:
                    self.sleep_fn(self.reconcile_delay_sec)
                recovered = self._get_public_runtime(f"runtimes/{runtime_id}")
                if recovered is not None:
                    return AttemptOutcome(status=STATUS_OK, assignment=recovered, elapsed_sec=elapsed, reconciled=True), posts_used
                return AttemptOutcome(status=STATUS_TRANSIENT_503, elapsed_sec=elapsed, detail=f"Public API HTTP {st}"), posts_used
            return AttemptOutcome(status=STATUS_NETWORK_ERROR, elapsed_sec=elapsed, detail=f"Public API HTTP {st}: {extract_error_message(body)}"), posts_used

        op = parse_json_safe(body)
        op_name = str(op.get("name") or "")
        op_path = op_name if op_name.startswith("operations/") else f"operations/{op_name}"

        polls = 0
        while not op.get("done"):
            if not op_name:
                return AttemptOutcome(status=STATUS_NETWORK_ERROR, detail="CreateRuntime returned incomplete operation without name"), posts_used
            if polls >= self.public_max_wait_polls:
                recovered = self._get_public_runtime(f"runtimes/{runtime_id}")
                if recovered is not None:
                    return AttemptOutcome(status=STATUS_OK, assignment=recovered, elapsed_sec=self.monotonic_fn() - t0, reconciled=True), posts_used
                return (
                    AttemptOutcome(
                        status=STATUS_READ_TIMEOUT,
                        elapsed_sec=self.monotonic_fn() - t0,
                        detail=f"Timed out waiting for Public API operation {op_name} after {polls} wait polls",
                    ),
                    posts_used,
                )
            polls += 1
            wait_http_timeout = max(float(self.public_wait_timeout_sec) + 30.0, self.request_timeout)
            try:
                w_resp = self._public_request(
                    "GET",
                    f"/v1/{op_path}:wait",
                    params={"timeout": f"{self.public_wait_timeout_sec}s"},
                    timeout=wait_http_timeout,
                )
            except requests.exceptions.ReadTimeout:
                continue
            except Exception as exc:
                return AttemptOutcome(status=STATUS_NETWORK_ERROR, elapsed_sec=self.monotonic_fn() - t0, detail=f"waitOperation error: {exc}"), posts_used

            w_st = getattr(w_resp, "status_code", None)
            w_body = getattr(w_resp, "text", "") or ""
            if not getattr(w_resp, "ok", False):
                if w_st in (401, 403):
                    return AttemptOutcome(status=STATUS_AUTH_ERROR, elapsed_sec=self.monotonic_fn() - t0, detail=f"waitOperation HTTP {w_st}: {extract_error_message(w_body)}"), posts_used
                if w_st in (502, 503, 504):
                    self.sleep_fn(2.0)
                    continue
                return AttemptOutcome(status=STATUS_NETWORK_ERROR, elapsed_sec=self.monotonic_fn() - t0, detail=f"waitOperation HTTP {w_st}: {extract_error_message(w_body)}"), posts_used
            op = parse_json_safe(w_body)

        elapsed = self.monotonic_fn() - t0
        err_obj = op.get("error")
        if isinstance(err_obj, dict) and err_obj:
            if err_obj.get("code") == 6:  # ALREADY_EXISTS
                recovered = self._get_public_runtime(f"runtimes/{runtime_id}")
                if recovered is not None:
                    return AttemptOutcome(status=STATUS_OK, assignment=recovered, elapsed_sec=elapsed, reconciled=True), posts_used
            mapped_status, detail = classify_public_operation_error(err_obj, cand.accelerator)
            return AttemptOutcome(status=mapped_status, elapsed_sec=elapsed, detail=detail), posts_used

        rt_obj = op.get("response")
        if isinstance(rt_obj, dict):
            parsed = parse_public_runtime_dict(rt_obj)
            if parsed is not None:
                parsed = self._enrich_public_assignment_endpoint(parsed)
                return AttemptOutcome(status=STATUS_OK, assignment=parsed, elapsed_sec=elapsed), posts_used

        # Final fallback check via runtime_id / assignment diff
        recovered = self._get_public_runtime(f"runtimes/{runtime_id}")
        if recovered is not None:
            return AttemptOutcome(status=STATUS_OK, assignment=recovered, elapsed_sec=elapsed, reconciled=True), posts_used
        pub_list, _, _ = self.list_public_runtimes()
        if pub_list:
            for item in pub_list:
                item = self._enrich_public_assignment_endpoint(item)
                if item.endpoint not in pre_endpoints and assignment_matches_candidate(item, cand):
                    return AttemptOutcome(status=STATUS_OK, assignment=item, elapsed_sec=elapsed, reconciled=True), posts_used
        return AttemptOutcome(status=STATUS_NETWORK_ERROR, elapsed_sec=elapsed, detail="Operation done without runtime response"), posts_used

    # -- High-level orchestrator --------------------------------------------

    def allocate(
        self,
        *,
        session_name: str,
        fallback_order: str,
        wait_mode: bool = False,
        max_wait_attempts: int = 5,
        max_assign_posts: int = 12,
        reuse_existing: bool = True,
    ) -> AllocResult:
        candidates = parse_fallback_order(fallback_order)
        if not candidates:
            msg = f"No valid candidates parsed from GPU_FALLBACK_ORDER='{fallback_order}'."
            log_err(f"ERROR: {msg}")
            return AllocResult(ok=False, status=STATUS_NO_ELIGIBLE_CANDIDATES, detail=msg)

        # 1. Pre-flight check
        info = self.preflight()
        if info.auth_error:
            log_err(f"ERROR: {info.auth_error}")
            return AllocResult(ok=False, status=STATUS_AUTH_ERROR, api_mode=info.api_mode, detail=info.auth_error)

        bal_str = f"{info.balance:.2f} CU" if info.balance is not None else "unknown"
        log_err(
            f"Preflight OK (mode={info.api_mode}, balance={bal_str}, "
            f"active_assignments={len(info.active_assignments)})."
        )

        # 2. Check existing active assignments for clean reuse (BEFORE balance or new POSTs)
        pre_endpoints = {a.endpoint for a in info.active_assignments if a.endpoint}
        if reuse_existing and info.active_assignments:
            for cand in candidates:
                for existing in info.active_assignments:
                    if assignment_matches_candidate(existing, cand):
                        existing = self._enrich_public_assignment_endpoint(existing)
                        self.save_session(session_name, existing, via=f"reuse-{info.api_mode}")
                        log_err(
                            f"Reusing existing active {existing.accelerator}/{existing.machine_shape} "
                            f"assignment '{existing.endpoint}' (matches {cand.spec_key})."
                        )
                        return AllocResult(
                            ok=True,
                            status=STATUS_REUSED,
                            endpoint=existing.endpoint,
                            runtime_name=existing.runtime_name,
                            accelerator=existing.accelerator,
                            variant=existing.variant,
                            machine_shape=existing.machine_shape,
                            reused=True,
                            api_mode=info.api_mode,
                            total_posts=0,
                            detail=f"Reused existing assignment matching {cand.spec_key}",
                        )
            non_matching = ", ".join(
                f"{a.endpoint}({a.accelerator}/{a.machine_shape})" for a in info.active_assignments
            )
            log_err(f"Existing non-matching assignment(s) active on server: {non_matching} (will not hijack).")

        # 3. Balance check for paid-only tiers
        if info.balance is not None and info.balance <= 0 and all(c.requires_paid for c in candidates):
            msg = (
                f"Compute unit balance is {info.balance:.2f} CU; cannot allocate paid tier(s): "
                f"{', '.join(c.spec_key for c in candidates)}."
            )
            log_err(f"ERROR: {msg}")
            return AllocResult(
                ok=False,
                status=STATUS_INSUFFICIENT_BALANCE,
                api_mode=info.api_mode,
                detail=msg,
            )

        # 4. Eligibility filtering
        active_candidates = self.filter_eligible_candidates(candidates, info)
        if not active_candidates:
            msg = (
                f"No eligible candidates remain from '{fallback_order}' "
                f"(eligibleGpus={sorted(info.eligible_gpus) if info.eligible_gpus is not None else 'n/a'})."
            )
            log_err(f"ERROR: {msg}")
            return AllocResult(
                ok=False,
                status=STATUS_NO_ELIGIBLE_CANDIDATES,
                api_mode=info.api_mode,
                detail=msg,
            )

        # 5. Bounded allocation rounds with circuit breakers & jittered backoff
        total_posts = 0
        max_rounds = max(1, int(max_wait_attempts)) if wait_mode else 1
        max_posts = max(1, int(max_assign_posts))
        backoff_sec = 90
        last_detail = ""

        for round_num in range(1, max_rounds + 1):
            round_attempts = 0
            round_gfe_30s_503 = 0

            for cand in list(active_candidates):
                budget_left = max_posts - total_posts
                if budget_left <= 0:
                    msg = f"Reached MAX_ASSIGN_POSTS ({max_posts}) safety cap; stopping to avoid Colab anti-abuse throttling."
                    log_err(f"ERROR: {msg}")
                    return AllocResult(
                        ok=False,
                        status=STATUS_POST_BUDGET_EXCEEDED,
                        api_mode=info.api_mode,
                        total_posts=total_posts,
                        detail=msg,
                    )

                log_err(
                    f"Allocating {cand.label} ({cand.spec_key}) via {info.api_mode} API "
                    f"(round {round_num}/{max_rounds}, post budget {total_posts + 1}/{max_posts})..."
                )
                round_attempts += 1

                if info.api_mode == "public":
                    outcome, used = self._assign_public_candidate(cand, pre_endpoints, budget_left)
                else:
                    outcome, used = self._assign_tunnel_candidate(cand, pre_endpoints, budget_left)
                total_posts += used
                last_detail = outcome.detail

                if outcome.status == STATUS_OK and outcome.assignment is not None:
                    a = outcome.assignment
                    self.save_session(session_name, a, via=f"alloc-{info.api_mode}")
                    log_err(
                        f"Allocated {a.accelerator}/{a.machine_shape} ({a.endpoint}) "
                        f"via {info.api_mode} API in {outcome.elapsed_sec:.1f}s!"
                    )
                    return AllocResult(
                        ok=True,
                        status=STATUS_OK,
                        endpoint=a.endpoint,
                        runtime_name=a.runtime_name,
                        accelerator=a.accelerator,
                        variant=a.variant,
                        machine_shape=a.machine_shape,
                        reused=False,
                        reconciled=outcome.reconciled,
                        api_mode=info.api_mode,
                        total_posts=total_posts,
                        detail=outcome.detail or "Allocated",
                    )

                if outcome.gfe_30s_503:
                    round_gfe_30s_503 += 1

                # Circuit breaker: hard-abort statuses stop immediately (including --wait)
                if outcome.status in HARD_ABORT_STATUSES:
                    self._emit_hard_abort_guidance(outcome, info)
                    return AllocResult(
                        ok=False,
                        status=outcome.status,
                        api_mode=info.api_mode,
                        total_posts=total_posts,
                        detail=outcome.detail,
                    )

                # Drop-candidate statuses remove this spec for all subsequent rounds
                if outcome.status in DROP_CANDIDATE_STATUSES:
                    log_err(f"{cand.label} permanently rejected ({outcome.status}: {outcome.detail}); dropping from remaining rounds.")
                    active_candidates = [c for c in active_candidates if c != cand]
                    continue

                log_err(f"{cand.label} unavailable ({outcome.status}: {outcome.detail}); trying next candidate...")

            if not active_candidates:
                msg = f"All candidates were rejected by backend ({last_detail})."
                log_err(f"ERROR: {msg}")
                return AllocResult(
                    ok=False,
                    status=STATUS_NO_ELIGIBLE_CANDIDATES,
                    api_mode=info.api_mode,
                    total_posts=total_posts,
                    detail=msg,
                )

            if round_num == 1 and info.api_mode == "tunnel" and round_attempts > 0 and round_gfe_30s_503 == round_attempts:
                log_err(
                    "DIAGNOSTIC: Every eligible GPU hit the ~30s GFE HTTP 503 timeout on legacy /tun/m/assign.\n"
                    "  Recommended fixes:\n"
                    "    1. Ensure Colab Terms of Service was accepted once in a browser at https://colab.research.google.com/\n"
                    "    2. Set COLAB_QUOTA_PROJECT=<free-gcp-project-id> in config.env (after enabling colaboratory.googleapis.com;\n"
                    "       no GCP billing required) to use the Colab Public API LRO (200s deadline, avoids 30s GFE timeout).\n"
                    "    3. Or connect in Colab Web UI now and run './colabctl.sh takeover'."
                )

            if not wait_mode or round_num >= max_rounds:
                break
            if total_posts >= max_posts:
                msg = f"Reached MAX_ASSIGN_POSTS ({max_posts}) safety cap; stopping."
                log_err(f"ERROR: {msg}")
                return AllocResult(
                    ok=False,
                    status=STATUS_POST_BUDGET_EXCEEDED,
                    api_mode=info.api_mode,
                    total_posts=total_posts,
                    detail=msg,
                )

            jitter = self.jitter_fn(0, 30)
            sleep_sec = backoff_sec + jitter
            log_err(
                f"All eligible tiers unavailable in round {round_num}/{max_rounds}; "
                f"backing off {sleep_sec}s (base={backoff_sec}s + jitter={jitter}s)..."
            )
            self.sleep_fn(sleep_sec)
            backoff_sec = min(300, backoff_sec * 2)

        msg = (
            f"All candidates in GPU_FALLBACK_ORDER ({fallback_order}) unavailable "
            f"(mode={info.api_mode}, posts={total_posts}, last={last_detail}). "
            f"Tip: connect in Colab Web UI then run './colabctl.sh takeover'."
        )
        log_err(f"ERROR: {msg}")
        return AllocResult(
            ok=False,
            status=STATUS_EXHAUSTED,
            api_mode=info.api_mode,
            total_posts=total_posts,
            detail=msg,
        )

    def _emit_hard_abort_guidance(self, outcome: AttemptOutcome, info: PreflightInfo) -> None:
        log_err(f"ABORT ({outcome.status}): {outcome.detail}")
        if outcome.status == STATUS_OUTCOME_DENYLISTED:
            log_err(
                "CRITICAL: Stop all automated allocation scripts immediately. "
                "Appeal via Colab Web UI (Help > Send feedback) if this block is in error."
            )
        elif outcome.status == STATUS_RECAPTCHA_REQUIRED:
            log_err(
                "Action required: Open https://colab.research.google.com/ in a browser to complete verification "
                "and connect a GPU, then run './colabctl.sh takeover'."
            )
        elif outcome.status == STATUS_TOO_MANY_ASSIGNMENTS:
            if info.active_assignments:
                listing = ", ".join(
                    f"{a.endpoint} ({a.accelerator}/{a.machine_shape})" for a in info.active_assignments
                )
                log_err(f"Active server assignments holding slot(s): {listing}")
            log_err(
                "Action required: Run './colabctl.sh takeover' to attach an existing session, "
                "or 'colab sessions' + 'colab stop -s <endpoint>' to free a slot."
            )
        elif outcome.status == STATUS_OUTCOME_QUOTA_EXCEEDED:
            log_err(
                "Action required: Check 'colab usage' / Colab quota limits before retrying."
            )
        elif outcome.status == STATUS_AUTH_ERROR:
            log_err(
                "Action required: Check 'colab whoami' or re-authenticate (if using COLAB_QUOTA_PROJECT, "
                "verify colaboratory.googleapis.com is enabled on that GCP project)."
            )

    # -- 3-state remote session check & state sync --------------------------

    def check_state(
        self,
        *,
        session_name: str,
        expected_endpoint: str = "",
        runtime_name: str = "",
    ) -> str:
        """Return PRESENT | ABSENT | UNKNOWN and refresh local SessionState fields."""
        local_s = self.store.get(session_name) if self.store is not None else None
        target_ep = (expected_endpoint or "").strip() or (local_s.endpoint if local_s else "")
        target_rt = (runtime_name or "").strip()
        target_url = normalize_proxy_url(local_s.url) if local_s else ""

        tun_list, tun_st, _ = self.list_tunnel_assignments()
        pub_list: Optional[List[ServerAssignment]] = None
        if self.quota_project:
            pub_list, _, _ = self.list_public_runtimes()

        if tun_list is None and pub_list is None:
            return "UNKNOWN"

        if pub_list is not None:
            assignments = self._merge_assignments(pub_list, tun_list)
        else:
            assignments = tun_list or []

        if not target_ep and not target_rt:
            return "ABSENT"

        match: Optional[ServerAssignment] = None
        for a in assignments:
            if target_rt and a.runtime_name and a.runtime_name == target_rt:
                match = a
                break
            if target_ep and a.endpoint and a.endpoint == target_ep:
                match = a
                break
        if match is None and target_url:
            for a in assignments:
                if normalize_proxy_url(a.url) == target_url:
                    match = a
                    break

        if match is None:
            # Avoid false ABSENT if the authoritative API for this identifier was unreachable.
            if target_rt and self.quota_project and pub_list is None:
                return "UNKNOWN"
            if target_ep and not target_ep.startswith("r-") and tun_list is None:
                return "UNKNOWN"
            return "ABSENT"

        # Refresh token/url AND sync server-authoritative hardware fields (PR #370)
        if local_s is not None and self.store is not None:
            if match.endpoint:
                local_s.endpoint = match.endpoint
            local_s.token = match.token
            local_s.url = match.url
            local_s.token_expires_at = match.token_expires_at
            local_s.accelerator = match.accelerator
            local_s.variant = match.variant
            local_s.machine_shape = match.machine_shape
            self.store.add(local_s)

        return "PRESENT"

    # -- Teardown (Public API + Tunnel fallback) ----------------------------

    def delete_session(
        self,
        *,
        session_name: str,
        endpoint: str = "",
        runtime_name: str = "",
    ) -> Dict[str, Any]:
        local_s = self.store.get(session_name) if self.store is not None else None
        ep = (endpoint or "").strip() or (local_s.endpoint if local_s else "")
        rt_name = (runtime_name or "").strip()
        if not rt_name and self.quota_project and ep.startswith("r-"):
            rt_name = f"runtimes/{ep}"

        # Best-effort kernel shutdown first
        if local_s is not None and local_s.url and local_s.token:
            try:
                from colab_cli.runtime import ColabRuntime

                ColabRuntime(local_s.url, local_s.token, kernel_id=local_s.kernel_id).stop(
                    shutdown_kernel=True
                )
            except Exception:
                pass

        deleted_via = ""
        last_err = ""

        # Prefer Public API DELETE when quota_project + runtime_name are available
        if self.quota_project and rt_name:
            target = rt_name if rt_name.startswith("runtimes/") else f"runtimes/{rt_name}"
            try:
                resp = self._public_request(
                    "DELETE",
                    f"/v1beta/{target}",
                    params={"allowMissing": "true"},
                    timeout=30.0,
                )
                if getattr(resp, "ok", False) or getattr(resp, "status_code", None) == 404:
                    deleted_via = "public"
                else:
                    st = getattr(resp, "status_code", None)
                    body = getattr(resp, "text", "") or ""
                    last_err = f"Public DELETE HTTP {st}: {extract_error_message(body)}"
                    log_err(f"WARNING: {last_err}; falling back to tunnel unassign...")
            except Exception as exc:
                last_err = f"Public DELETE error: {exc}"
                log_err(f"WARNING: {last_err}; falling back to tunnel unassign...")

        # Fallback to tunnel unassign
        if not deleted_via and ep and not ep.startswith("r-"):
            try:
                g_resp = self._tunnel_request("GET", f"{TUN_ENDPOINT}/unassign/{ep}", timeout=30.0)
                if getattr(g_resp, "ok", False):
                    xsrf = parse_json_safe(getattr(g_resp, "text", "")).get("token")
                    if xsrf:
                        p_resp = self._tunnel_request(
                            "POST",
                            f"{TUN_ENDPOINT}/unassign/{ep}",
                            headers={"X-Goog-Colab-Token": str(xsrf)},
                            timeout=30.0,
                        )
                        if getattr(p_resp, "ok", False) or getattr(p_resp, "status_code", None) == 404:
                            deleted_via = "tunnel"
                        else:
                            last_err = f"Tunnel unassign POST HTTP {getattr(p_resp, 'status_code', None)}"
                elif getattr(g_resp, "status_code", None) == 404:
                    deleted_via = "tunnel-already-gone"
                else:
                    last_err = f"Tunnel unassign GET HTTP {getattr(g_resp, 'status_code', None)}"
            except Exception as exc:
                last_err = f"Tunnel unassign error: {exc}"

        if deleted_via:
            if self.store is not None and local_s is not None:
                self.store.remove(session_name)
            if self.history is not None:
                try:
                    self.history.log_event(
                        session_name, "session_terminated", {"reason": "user_requested", "via": deleted_via}
                    )
                except Exception:
                    pass

        return {"ok": bool(deleted_via), "via": deleted_via, "detail": last_err}


# ---------------------------------------------------------------------------
# Runtime Credential Wiring & CLI Entrypoint
# ---------------------------------------------------------------------------


def build_live_allocator(
    *,
    quota_project: str = "",
    request_timeout: float = 180.0,
    assign_retries: int = 0,
) -> ColabAllocator:
    from google.auth.transport.requests import AuthorizedSession
    from colab_cli.auth import get_credentials
    from colab_cli.common import state

    with contextlib.redirect_stdout(sys.stderr):
        tunnel_sess = get_credentials(state.client_oauth_config, provider=state.auth_provider)

    pub_sess = None
    qp = (quota_project or "").strip()
    if qp:
        creds = getattr(tunnel_sess, "credentials", None)
        if creds is not None and hasattr(creds, "with_quota_project"):
            try:
                pub_sess = AuthorizedSession(creds.with_quota_project(qp))
            except Exception as exc:
                log_err(f"WARNING: Could not bind quota_project '{qp}' on credentials ({exc}); using header only.")
                pub_sess = tunnel_sess
        else:
            pub_sess = tunnel_sess

    return ColabAllocator(
        tunnel_session=tunnel_sess,
        public_session=pub_sess,
        quota_project=qp,
        store=state.store,
        history=state.history,
        request_timeout=request_timeout,
        assign_retries=assign_retries,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hardened Colab GPU allocator & state helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_alloc = sub.add_parser("allocate", help="Allocate or reuse a Colab runtime")
    p_alloc.add_argument("--session-name", required=True)
    p_alloc.add_argument("--fallback-order", required=True)
    p_alloc.add_argument("--quota-project", default="")
    p_alloc.add_argument("--request-timeout", type=float, default=180.0)
    p_alloc.add_argument("--assign-retries", type=int, default=0)
    p_alloc.add_argument("--wait", action="store_true")
    p_alloc.add_argument("--max-wait-attempts", type=int, default=5)
    p_alloc.add_argument("--max-assign-posts", type=int, default=12)
    p_alloc.add_argument("--reuse-existing", dest="reuse_existing", action="store_true", default=True)
    p_alloc.add_argument("--no-reuse-existing", dest="reuse_existing", action="store_false")

    p_chk = sub.add_parser("check-state", help="3-state remote session check + metadata sync")
    p_chk.add_argument("--session-name", required=True)
    p_chk.add_argument("--expected-endpoint", default="")
    p_chk.add_argument("--runtime-name", default="")
    p_chk.add_argument("--quota-project", default="")

    p_del = sub.add_parser("delete", help="Stop and delete a Colab runtime")
    p_del.add_argument("--session-name", required=True)
    p_del.add_argument("--endpoint", default="")
    p_del.add_argument("--runtime-name", default="")
    p_del.add_argument("--quota-project", default="")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.cmd == "allocate":
            alloc = build_live_allocator(
                quota_project=args.quota_project,
                request_timeout=args.request_timeout,
                assign_retries=args.assign_retries,
            )
            res = alloc.allocate(
                session_name=args.session_name,
                fallback_order=args.fallback_order,
                wait_mode=args.wait,
                max_wait_attempts=args.max_wait_attempts,
                max_assign_posts=args.max_assign_posts,
                reuse_existing=args.reuse_existing,
            )
            print(json.dumps(asdict(res), ensure_ascii=False))
            return 0 if res.ok else 1

        if args.cmd == "check-state":
            alloc = build_live_allocator(quota_project=args.quota_project, request_timeout=30.0)
            st = alloc.check_state(
                session_name=args.session_name,
                expected_endpoint=args.expected_endpoint,
                runtime_name=args.runtime_name,
            )
            print(f"STATE={st}")
            return 0

        if args.cmd == "delete":
            alloc = build_live_allocator(quota_project=args.quota_project, request_timeout=30.0)
            out = alloc.delete_session(
                session_name=args.session_name,
                endpoint=args.endpoint,
                runtime_name=args.runtime_name,
            )
            print(json.dumps(out, ensure_ascii=False))
            return 0 if out.get("ok") else 1
    except BaseException as exc:
        if args.cmd == "check-state":
            print("STATE=UNKNOWN")
            return 0
        log_err(f"ERROR: {exc}")
        print(json.dumps({"ok": False, "status": STATUS_NETWORK_ERROR, "detail": str(exc)}))
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
