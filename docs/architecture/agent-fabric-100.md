# 100-Agent Workforce and Persistent Communication Fabric

## Goal
Provide 100 distinct specialist agent profiles with stable identities, unique domain missions and specialist skill bundles, while sharing expert coding, skill creation, plugin creation and inter-agent communication foundations.

## Components
- `agents/catalog.json`: canonical runtime profile catalog.
- `.github/agents/*.agent.md`: individual agent instruction profiles.
- `UniversalAgentRegistry`: validates catalog skill contracts and duplicate slugs, IDs and content fingerprints.
- `PersistentMessageBus`: SQLite-backed mailboxes, correlated task history, exclusive claims and owner-checked acknowledgement.

## Message lifecycle
`pending → claimed → acknowledged`. Related messages share a `correlation_id`; a new process can reopen the same SQLite database and retrieve history.

## Identity
Every agent has a unique stable ID, domain slug, and specialist skill bundle. SHA-256 fingerprints are derived from canonical profile content. They are practical identity markers, not an absolute mathematical guarantee of uniqueness.

## Boundaries
This milestone defines agent profiles and a durable message store; it does not create 100 independent model instances, autonomous background workers, unrestricted tool access, or an operating-system sandbox. SQLite is single-host persistence, not a distributed broker. Actual execution requires a configured model provider and explicit tools. External side effects, secrets access and production changes need human approval.
