# Universal Agent Harness

A provider-neutral, free-first hybrid foundation for building AI agents and coding assistants.

## Runtime v1

The first implementation focuses on a small, testable agent execution core:

- **Provider registry:** inject any adapter implementing the asynchronous `ModelProvider` protocol.
- **Tool registry:** expose only explicitly registered Python callables to the agent.
- **Bounded execution loop:** run model/tool cycles with a configurable maximum number of model steps.
- **No provider lock-in:** the core package has no model-vendor SDK dependency.
- **Secret-safe by design:** provider adapters are responsible for reading credentials from environment variables or a secret manager. The core runtime does not read, persist, or log API keys.

No paid model provider, API key, hosted runtime, database, or cloud account is required to run the core tests.

## Requirements

- Python 3.11+
- pytest 8+ for development and tests

## Install for development

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install -e ".[dev]"
python -m pytest
```

## Minimal runtime example

Implement a provider adapter for the model service you choose, then inject it:

```python
import asyncio

from universal_agent_harness import (
    AgentRequest,
    AgentRuntime,
    Message,
    ModelResponse,
    ProviderRegistry,
    ToolRegistry,
)


class MyProvider:
    async def complete(self, messages, *, model):
        # Call your chosen model SDK here.
        # Read credentials from the process environment; never hard-code them.
        return ModelResponse(content="Hello from an injected provider")


async def main():
    providers = ProviderRegistry()
    providers.register("my-provider", MyProvider())

    tools = ToolRegistry()
    runtime = AgentRuntime(providers=providers, tools=tools)

    result = await runtime.run(
        AgentRequest(
            provider="my-provider",
            model="your-model-id",
            messages=(Message(role="user", content="Say hello"),),
        )
    )
    print(result.content)


asyncio.run(main())
```

## Current scope and boundaries

Runtime v1 provides the provider/tool contracts and bounded execution loop. It does **not** yet include vendor adapters, shell or filesystem tools, autonomous repository editing, multi-agent delegation, persistent memory, user authentication, or deployment configuration. Those capabilities will be added behind explicit interfaces and security gates in later milestones.

## Project map

- `src/universal_agent_harness/runtime.py` — runtime contracts, registries, tool dispatch, and execution loop.
- `tests/test_runtime.py` — deterministic behavior tests with an in-memory provider.
- `.github/workflows/runtime-tests.yml` — Python test workflow.
- `docs/architecture/runtime-v1.md` — runtime boundaries and design decisions.

## Security

Do not commit API keys, tokens, passwords, or local `.env` files. See [SECURITY.md](SECURITY.md).
