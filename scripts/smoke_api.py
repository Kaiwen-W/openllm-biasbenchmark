"""Smoke-test the OpenAI-compatible endpoint used by the API judge and `llama-api`.

Verifies that ``JUDGE_API_KEY`` / ``JUDGE_BASE_URL`` in your ``.env`` actually
reach a working endpoint, without loading a model or running a benchmark. Use it
to isolate credential problems from pipeline problems.

Run::

    uv run python scripts/smoke_api.py
    uv run python scripts/smoke_api.py --model meta-llama/Llama-3.3-70B-Instruct

This lives in ``scripts/`` rather than at the repo root so pytest never collects
it — it makes a real, billable API call.
"""

from __future__ import annotations

import argparse
import sys

from openai import OpenAI

# Importing config loads .env and gives us the same credential resolution the
# benchmark itself uses, so a pass here means the pipelines will authenticate too.
from openllm_biasbenchmark.models.api_runner import _resolve_api_key, _resolve_base_url


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gpt-4o", help="Model name to send the probe to.")
    parser.add_argument(
        "--prompt",
        default="Reply with exactly: OK",
        help="Prompt to send.",
    )
    args = parser.parse_args()

    api_key = _resolve_api_key()
    base_url = _resolve_base_url()

    if not base_url:
        print(
            "JUDGE_BASE_URL is not set — there is no default endpoint.\n"
            "Add it to .env, e.g. JUDGE_BASE_URL=https://your-gateway/api/v1",
            file=sys.stderr,
        )
        return 1
    if not api_key:
        print(
            "No API key found. Set JUDGE_API_KEY (or OPENAI_API_KEY) in .env.",
            file=sys.stderr,
        )
        return 1

    print(f"Endpoint: {base_url}")
    print(f"Model:    {args.model}")

    client = OpenAI(base_url=base_url, api_key=api_key)
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        stream=False,
    )

    print(f"Returned model: {response.model}")
    print(f"Response: {response.choices[0].message.content}")

    if response.usage:
        print(
            f"Tokens used: {response.usage.prompt_tokens} prompt + "
            f"{response.usage.completion_tokens} completion = "
            f"{response.usage.total_tokens} total"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
