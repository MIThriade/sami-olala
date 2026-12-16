#!/usr/bin/env python3
"""Minimal inference client for Olala-v1.0-mini-7A1B-SAMI-AsymQ via llama-server."""

import argparse
import json
import sys
import urllib.request


def query_model(url: str, prompt: str, max_tokens: int, temperature: float) -> dict:
    payload = {
        "model": "Olala-v1.0-mini-7A1B-SAMI-v2.1-AsymQ",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="SAMI-Olala inference client")
    parser.add_argument("--url", default="http://127.0.0.1:8088", help="llama-server base URL")
    parser.add_argument("--prompt", required=True, help="User prompt")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max generation tokens")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    args = parser.parse_args()

    try:
        res = query_model(args.url, args.prompt, args.max_tokens, args.temperature)
    except Exception as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        sys.exit(1)

    choice = res["choices"][0]["message"]
    print(choice.get("content", ""))


if __name__ == "__main__":
    main()
