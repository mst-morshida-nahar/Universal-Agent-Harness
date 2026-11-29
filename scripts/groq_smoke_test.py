"""Run one live Groq inference using GROQ_API_KEY from the environment.

Usage:
    python scripts/groq_smoke_test.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from universal_agent_harness import create_groq_agent_service  # noqa: E402


async def main() -> int:
    try:
        agents = create_groq_agent_service()
        result = await agents.run(
            "planner",
            "Reply with exactly: GROQ_CONNECTION_OK",
            max_steps=1,
        )
    except Exception as exc:
        # Do not print request headers, environment values, or credential data.
        print(f"Groq smoke test failed ({type(exc).__name__}). Check local configuration and provider status.", file=sys.stderr)
        return 1

    print(result.content)
    return 0 if "GROQ_CONNECTION_OK" in result.content else 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
