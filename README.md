# Universal Agent Harness

A provider-neutral, free-first hybrid foundation for building AI agents and coding assistants.

## Runtime and model gateway

The project provides a small asynchronous agent runtime with provider adapters, named model routes, and role-based specialist agents.

- **Provider-neutral core:** adapters implement one async model interface.
- **Groq Cloud adapter:** optional official Groq Python SDK integration.
- **Model gateway:** map logical route names to provider/model pairs.
- **Specialist agent catalog:** planner, coder, reviewer, researcher, and tester profiles.
- **Explicit tool allow-list:** only registered Python callables can be invoked.
- **Bounded execution:** configurable model-step limit prevents unbounded tool loops.
- **Secret-safe:** credentials are read from process environment and never committed.

The core has no mandatory model SDK or inference bill. Groq is an optional cloud adapter; a local Ollama adapter can implement the same protocol in a later milestone.

## Requirements

- Python 3.11+
- pytest 8+ for development and tests
- Optional: Groq Python SDK for Groq Cloud inference

## Install

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install -e ".[dev,groq]"
python -m pytest
```

## Configure Groq locally

Set the key in your shell or a local, ignored `.env` file. Never paste API keys into source code, commits, issue reports, or frontend code.

Windows PowerShell:

```powershell
$env:GROQ_API_KEY = "your-new-key"
$env:GROQ_MODEL = "llama-3.3-70b-versatile"
```

macOS/Linux:

```bash
export GROQ_API_KEY="your-new-key"
export GROQ_MODEL="llama-3.3-70b-versatile"
```

A safe variable-name template is available in `.env.example`. The runtime does not load dotenv files automatically; the process environment is the source of truth.\n\nAfter setting the environment variable and installing the optional SDK, run a one-request live check with `python scripts/groq_smoke_test.py`. This is opt-in and is not part of CI.

## Run a specialist agent

```python
import asyncio

from universal_agent_harness import create_groq_agent_service


async def main():
    agents = create_groq_agent_service()
    result = await agents.run("planner", "Plan a secure Python coding agent.")
    print(result.content)


asyncio.run(main())
```

Available specialist roles:

| Agent | Responsibility |
|---|---|
| `planner` | Task breakdown, dependencies, acceptance criteria |
| `coder` | Software design and implementation guidance |
| `reviewer` | Correctness, security, and regression review |
| `researcher` | Evidence-based technical research |
| `tester` | Test design and failure diagnosis |

All roles use the `groq-default` route by default. You can override the model with `GROQ_MODEL` or pass `model=` to `create_groq_agent_service`.

## Configure a custom route

```python
from universal_agent_harness import (
    AgentRuntime, Message, ModelGateway, ProviderRegistry, ToolRegistry
)

# Register any ModelProvider implementation, including a local model adapter.
providers = ProviderRegistry()
# providers.register("local", YourLocalProvider())

runtime = AgentRuntime(providers=providers, tools=ToolRegistry())
gateway = ModelGateway(runtime=runtime)
gateway.register_route("local-fast", provider="local", model="your-local-model")
```

## Security boundaries

The current ToolRegistry is an allow-list, **not an operating-system sandbox**. Do not register unrestricted shell, filesystem, network, or deployment tools for untrusted users until isolation, authorization, resource limits, and audit logging are implemented.

The current Groq adapter uses the official async SDK. Rate-limit and provider errors propagate to the caller; automatic retries and cross-provider fallback are not enabled yet.

## Project map

- `src/universal_agent_harness/runtime.py` — provider-neutral execution contracts and loop.
- `src/universal_agent_harness/groq_provider.py` — Groq Cloud adapter and message/tool-call translation.
- `src/universal_agent_harness/gateway.py` — named provider/model routing.
- `src/universal_agent_harness/agents.py` — specialist agent profiles and Groq bootstrap.
- `tests/` — deterministic tests using fake providers; no API key required.
- `.github/workflows/runtime-tests.yml` — CI test workflow.
- `docs/architecture/runtime-v1.md` — core runtime design.

## Secrets

Never commit API keys, access tokens, populated `.env` files, or credentials. See [SECURITY.md](SECURITY.md).
