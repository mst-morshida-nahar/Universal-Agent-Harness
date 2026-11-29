# Runtime v1 Architecture

## Goal

Provide a small provider-neutral agent runtime that can execute a model response, dispatch explicitly registered tools, and stop at a deterministic step limit. This is the first vertical slice of the wider Universal Agent Harness, not a claim that autonomous coding or production deployment is complete.

## Runtime flow

```text
Application
   |
   v
AgentRequest
   |
   v
AgentRuntime ---- ProviderRegistry ---- ModelProvider adapter
   |                                      (vendor/local transport)
   |
   +----------- ToolRegistry ----------- registered tool handlers
   |
   v
AgentResult
```

## Interfaces

- `ModelProvider.complete(messages, model=...)` is the only model transport contract required by the core.
- `ProviderRegistry` maps an application-defined provider name to an adapter instance.
- `ToolRegistry` is an explicit allow-list. It supports synchronous and asynchronous Python handlers.
- `AgentRuntime.run(AgentRequest)` is asynchronous and returns an `AgentResult` when the provider returns a response without tool calls.

## Execution and failure behavior

1. Resolve the requested provider. An unknown provider raises `ProviderNotFound`.
2. Send the current conversation to the provider.
3. Append the assistant response to the conversation.
4. If there are no tool calls, return the final content and model-step count.
5. If tool calls remain after the configured step limit, raise `MaxStepsExceeded`.
6. Resolve and execute each tool call in order. An unregistered tool raises `ToolNotFound`; tool exceptions propagate to the caller.
7. Append each tool result as a tool message and continue the model loop.

The default maximum is eight model steps. A request with a value below one is rejected. There is no implicit retry, fallback provider, or automatic tool registration.

## Free-first hybrid constraints

- Core runtime dependencies are Python standard library only.
- Model SDKs are optional adapter-level dependencies, not core dependencies.
- A local model adapter and cloud model adapters can implement the same protocol.
- The core never reads or stores provider credentials.
- Tests use an in-memory deterministic provider; they require no API keys or paid inference.

## Explicitly out of scope for v1

Provider SDK integrations, model routing/fallback, planner/subagents, persistent memory, shell/filesystem/browser tools, sandboxing, user/tenant authentication, database persistence, frontend, and deployment automation. Tool execution is not a security sandbox; untrusted tools must not be registered until the separate isolation and authorization layer exists.
