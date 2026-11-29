# Runtime and Gateway Architecture

## Overview

The runtime remains provider-neutral. Provider adapters translate between the shared message contract and a model vendor's transport. A named model gateway routes logical profiles to provider/model pairs. Specialist agents provide role-specific system instructions and invoke the same gateway.

## Flow

```text
Caller
  |
  v
AgentService ---- AgentCatalog (planner / coder / reviewer / researcher / tester)
  |
  v
ModelGateway ---- named route -> provider + model
  |
  v
AgentRuntime ---- ProviderRegistry ---- GroqProvider / future OllamaProvider
  |
  +--------------- ToolRegistry (explicit allow-list)
  |
  v
AgentResult
```

## Groq integration

- Uses the official asynchronous `groq.AsyncGroq` SDK.
- Reads `GROQ_API_KEY` from the process environment at service construction.
- Uses `GROQ_MODEL` or the current configured default model identifier.
- Converts runtime messages and tool-call arguments to Groq chat-completion payloads.
- Converts Groq tool calls back into provider-neutral `ToolCall` objects.
- Never prints, persists, or returns the API key.
- The SDK is an optional package extra; mock-provider tests do not need it.

## Specialist roles

The initial catalog has five independent role profiles: planner, coder, reviewer, researcher, and tester. These are role prompts sharing a configurable model route, not separate trained models or autonomous background processes. Each can be run through `AgentService.run(name, task)`.

## Rate limits and failures

Groq rate limits can apply to requests and tokens over multiple time windows. The adapter currently propagates SDK/API errors, including rate-limit errors, to the caller. Automatic retry, backoff, circuit breaking, quota tracking, and fallback to another provider are intentionally deferred so that retry semantics can be designed and tested explicitly.

## Security boundaries

The API key must be injected through the process environment or a secret manager. Never commit a populated `.env` file or expose a key in frontend code. The ToolRegistry is only an allow-list; it does not provide process isolation or an OS sandbox. Dangerous tools remain out of scope until authorization, sandboxing, resource limits, and audit records are in place.

## Free-first hybrid path

- The core runtime has no mandatory provider dependency.
- Groq Cloud is optional.
- A future Ollama adapter can register under a different provider name and use the same gateway.
- Deterministic tests use fake providers and require neither API keys nor paid inference.
