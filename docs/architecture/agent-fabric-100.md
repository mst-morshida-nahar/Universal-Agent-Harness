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

## Multi-agent orchestrator

`AgentOrchestrator` accepts a `WorkflowPlan` DAG. It validates unique step IDs, required fields, known dependencies and cycles before invoking any agent. It then dispatches each step to the named profile, injects direct dependency results into the downstream task, and records task/result messages under one correlation ID. Each task is claimed by exact message ID to avoid consuming older mailbox entries. Agent exceptions create a failure event and stop downstream execution.

`specialist_agent_catalog()` converts the canonical 100 profiles into runtime `AgentProfile` entries. `create_groq_universal_agent_service()` wires all 100 profiles to the configured Groq model route. The model/provider is shared; role identity, mission and skill prompts differ.

The initial reference workflow is `secure_software_delivery_workflow()`: software architect → backend engineer → QA and security review → release manager. The two review branches execute concurrently within the configured concurrency bound.

## Current milestone limits

- `DynamicWorkflowPlanner.create_plan()` asks the registered planner specialist for strict JSON, then validates exact schema, registered agent names, step bounds, dependencies and cycles before returning a `WorkflowPlan`. It only proposes a plan; it never executes it. The caller must explicitly pass the approved plan to `AgentOrchestrator.run()`.
- Bounded parallel execution is available. Automatic retries, timeout policy, and resumable workflow checkpoints are not implemented yet.
- Message history persists in local SQLite, but the workflow execution state is not yet recoverable automatically after a process crash.
- Agents share one configured model route; this does not instantiate 100 independent model processes.
- Model-initiated tool schemas and constrained tool execution are not yet connected to the provider adapter.
- SQLite is a single-host mailbox, not a distributed broker.
\n\n## Bounded parallel execution\n\nThe orchestrator derives topological dependency layers before executing any model calls. Independent steps in the same layer are run with `asyncio.gather`, in batches bounded by `max_concurrency` (default 4). The next layer starts only after the current batch succeeds. If one step fails, the current batch is allowed to settle, the first error is raised, and dependent downstream layers are not started. Results are stored in the original plan order within each layer for deterministic output.\n

## Workflow checkpoint, retry, and resume

The orchestrator persists workflow identity and each step's status/output in
SQLite. A resume request must provide the original correlation ID and exactly
match the workflow graph and objective; completed steps are restored and
skipped. Failed or interrupted steps are eligible to run again. Execution is
at-least-once across a crash between an external side effect and checkpoint
commit, so side-effecting operations must be idempotent and approval-gated.

Transient `TimeoutError`, `ConnectionError`, and `OSError` failures may be
retried up to `max_retries` additional attempts with exponential delay.
Agent calls have a configurable timeout (60 seconds by default). This does not
provide distributed leases, multi-host coordination, or exactly-once execution.
