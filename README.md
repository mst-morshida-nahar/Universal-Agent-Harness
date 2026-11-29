# Universal Agent Harness

A provider-neutral, free-first hybrid platform for a 100-specialist agent workforce.

## 100 specialist agents
The canonical runtime catalog is `agents/catalog.json`. Individual GitHub agent instruction profiles are stored in `.github/agents/`. Every specialist has a unique stable ID, distinct domain mission, and specialist skill bundle, plus shared expert-coding, agent-skill-creator, plugin-creator, and agent-communication capabilities.

```python
from universal_agent_harness import UniversalAgentRegistry
registry = UniversalAgentRegistry.load()
print(len(registry), registry.get("software-architect").name)
```

## Persistent agent communication
`PersistentMessageBus` stores messages, task handoffs, results, and correlated history in SQLite. It is local-first and has no paid-service dependency. Set `AGENT_FABRIC_DB` to choose the database path.

```python
from universal_agent_harness import PersistentMessageBus
bus = PersistentMessageBus()
task = bus.send(sender="software-architect", recipient="backend-engineer",
                kind="task", payload={"goal": "design the API"})
claimed = bus.claim_next("backend-engineer", worker_id="backend-worker-1")
# Process the task, then acknowledge it:
bus.acknowledge(claimed.message_id, worker_id="backend-worker-1")
history = bus.history(task.correlation_id)
```

Message states are `pending → claimed → acknowledged`. Claims are transactionally exclusive and only the claiming worker can acknowledge. Correlation IDs tie follow-up messages into one recoverable task conversation. This is a durable local message store, not yet a background scheduler or distributed multi-host broker.

## Existing model runtime
The async provider-neutral runtime and optional Groq adapter remain available. Groq credentials are read only from `GROQ_API_KEY`; never commit or paste API keys. Catalog and message-bus tests do not need a live API key.

## Install and test
```bash
python -m pip install -e ".[dev,groq]"
python -m pytest
```

## Security limits
The tool registry is an explicit allow-list, not an OS sandbox. Do not expose unrestricted shell, filesystem, network, or production deployment tools to untrusted agents. External side effects, secret access, and production changes must be gated by human approval before production use.
