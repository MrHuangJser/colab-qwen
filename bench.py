#!/usr/bin/env python3
"""Simple streaming throughput & TTFT benchmark for local Colab Qwen4 endpoint."""

import json
import os
import sys
import time
import urllib.request

PORT = os.environ.get("LOCAL_PORT", "8000")
MODEL = os.environ.get("SERVED_MODEL_NAME", "qwen4-35b-a3b")
API_KEY = os.environ.get("VLLM_API_KEY", "")
BASE_URL = f"http://127.0.0.1:{PORT}/v1"


def auth_headers(extra: dict | None = None) -> dict:
    h = dict(extra or {})
    if API_KEY:
        h["Authorization"] = f"Bearer {API_KEY}"
    return h


def run_case(name: str, prompt: str, max_tokens: int = 512) -> None:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=auth_headers({"Content-Type": "application/json"}),
        method="POST",
    )
    t_start = time.perf_counter()
    t_first = None
    chunks = 0
    usage = None

    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1

    t_end = time.perf_counter()
    total_s = t_end - t_start
    ttft_s = (t_first - t_start) if t_first else total_s
    decode_s = max(1e-6, (t_end - t_first) if t_first else total_s)
    comp_tokens = (usage or {}).get("completion_tokens", chunks)
    prompt_tokens = (usage or {}).get("prompt_tokens", 0)
    decode_tps = comp_tokens / decode_s
    e2e_tps = comp_tokens / total_s
    print(
        f"[{name}] prompt={prompt_tokens} tok | completion={comp_tokens} tok | "
        f"TTFT={ttft_s:.2f}s | decode={decode_tps:.1f} tok/s | e2e={e2e_tps:.1f} tok/s"
    )


def main() -> None:
    try:
        req = urllib.request.Request(f"{BASE_URL}/models", headers=auth_headers())
        with urllib.request.urlopen(req, timeout=10) as r:
            models = json.loads(r.read().decode("utf-8"))
        print("Connected models:", [m["id"] for m in models.get("data", [])])
    except Exception as e:
        print(f"ERROR: Cannot reach {BASE_URL}/models: {e}", file=sys.stderr)
        sys.exit(1)

    run_case(
        "code",
        "Write a complete, production-ready Python asyncio token-bucket rate limiter "
        "with per-key quotas, sliding window metrics, and pytest unit tests. No placeholders.",
        max_tokens=512,
    )
    run_case(
        "prose",
        "请用中文详细解释 Gated DeltaNet 与稀疏注意力（Sparse Attention）结合在 1M 长上下文推理中的优势与权衡。",
        max_tokens=512,
    )


if __name__ == "__main__":
    main()
