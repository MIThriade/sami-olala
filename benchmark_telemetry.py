#!/usr/bin/env python3
"""Throughput and latency telemetry check for Olala-v1.0-mini-7A1B-SAMI-AsymQ."""

import argparse
import json
import time
import urllib.request

DEFAULT_PROMPTS = [
    "Explain why Frobenius norm restoration matters for hyperspherical residual normalization.",
    "Solve step by step: How many primes <= 100 are coprime to 30?",
    "Write a minimal Python function to verify a SHA-256 checksum file.",
]


def run_probe(url: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "wall_sec": round(dt, 3),
        "completion_tokens": usage.get("completion_tokens", 0),
        "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 2),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SAMI-Olala telemetry benchmark")
    parser.add_argument("--url", default="http://127.0.0.1:8088", help="llama-server base URL")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens per probe")
    args = parser.parse_args()

    results = [run_probe(args.url, p, args.max_tokens) for p in DEFAULT_PROMPTS]
    print(json.dumps({"probes": results}, indent=2))


if __name__ == "__main__":
    main()
