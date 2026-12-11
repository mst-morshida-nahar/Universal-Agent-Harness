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

## Multi-agent orchestration

The orchestrator executes a validated dependency graph in dependency layers. Independent steps in a layer run concurrently, bounded by `max_concurrency` (default 4); downstream layers wait for all required upstream results. It passes dependency results to downstream specialists and records task/result/event messages under one correlation ID. It claims the exact message it dispatched, so older mailbox work is not accidentally consumed.

```python
import asyncio
from universal_agent_harness import (
    AgentOrchestrator,
    DynamicWorkflowPlanner,
    PersistentMessageBus,
    create_groq_universal_agent_service,
    secure_software_delivery_workflow,
)

agents = create_groq_universal_agent_service()
orchestrator = AgentOrchestrator(
    agent_service=agents,
    message_bus=PersistentMessageBus(),
)
result = asyncio.run(
    orchestrator.run(
        secure_software_delivery_workflow(),
        objective="Build a secure, tested API endpoint",\n        max_concurrency=4,
    )
)
print(result.content)
```


### Dynamic workflow planning

```python
planner = DynamicWorkflowPlanner(agent_service=agents)
proposed = asyncio.run(
    planner.create_plan(
        "Build a secure, tested API endpoint",
        max_plan_steps=8,
    )
)
# Review/approve the proposed DAG before explicitly executing it.
result = asyncio.run(
    orchestrator.run(proposed, objective="Build a secure, tested API endpoint")
)
```

The planner accepts strict JSON only, rejects unknown agent slugs, malformed steps,
missing dependencies, cycles, and plans over the configured step limit. Planning
and execution are separate calls: generating a plan never starts the proposed work.

The universal service exposes all 100 catalog agents as distinct role profiles on a configurable model route. They are specialist prompts sharing the configured model/provider, not 100 separately trained models. The included workflow runs QA and security review concurrently after implementation, then joins both results for the release manager. Groq calls require a valid local `GROQ_API_KEY` environment variable. Never paste keys into chat or commit them.

The runtime advertises only explicitly registered tool schemas to compatible providers. Tool arguments are checked against each registration contract before execution. Tools marked requires_approval=True are blocked unless an injected approval handler explicitly returns True. This is an application-level allow-list and approval gate, not an OS sandbox; never register unrestricted shell, filesystem, network, or production deployment tools for untrusted agents.

## Existing model runtime
The async provider-neutral runtime and optional Groq adapter remain available. Groq credentials are read only from `GROQ_API_KEY`; never commit or paste API keys. Catalog and message-bus tests do not need a live API key.

## Install and test
```bash
python -m pip install -e ".[dev,groq]"
python -m pytest
```

## Security limits
The tool registry is an explicit allow-list, not an OS sandbox. Do not expose unrestricted shell, filesystem, network, or production deployment tools to untrusted agents. External side effects, secret access, and production changes must be gated by human approval before production use.


### Workflow recovery

Workflow state is checkpointed in the same SQLite database as the message fabric.
Each completed step stores its agent, task, output, and attempt count. To resume
after a process restart, pass the original `correlation_id` and set
`resume=True`; the supplied objective and serialized workflow must match the
saved checkpoint. Completed steps are skipped and their saved outputs are
restored as downstream context.

`max_retries` bounds retries after the first attempt (default 1). Only
`TimeoutError`, `ConnectionError`, and `OSError` are retried, using bounded
exponential delay from `retry_delay`. Each model call is bounded by
`step_timeout` (default 60 seconds); pass `None` to disable it. These are
at-least-once execution semantics: if a process stops after an external side
effect but before the success checkpoint is written, a resumed step may run
again. Side-effecting tools therefore still require idempotency and human
approval. A distributed multi-host checkpoint store is not included.


### Secure model tool calling

Register only the functions an agent is allowed to invoke. Each tool can declare a JSON Schema argument contract. Tools that change external state should set requires_approval=True; without an approval handler that explicitly approves the call, the handler is never executed.

```python
from universal_agent_harness import ToolRegistry

def publish_release(version: str) -> str:
    return f"Release {version} published"

tools = ToolRegistry(approval_handler=my_human_approval_flow)
tools.register(
    "publish_release",
    publish_release,
    description="Publish an approved release",
    parameters={
        "type": "object",
        "properties": {"version": {"type": "string"}},
        "required": ["version"],
        "additionalProperties": False,
    },
    requires_approval=True,
)
```

Groq receives these function definitions and can return tool calls. The runtime rejects unknown tools, missing or extra arguments, invalid primitive types, and unapproved side effects before invoking handlers. Approval is an application callback; the repository does not ship a UI or identity-backed approval service yet. Registered tools run inside the host process, so they must be narrowly scoped and independently sandboxed where necessary.


## Agent permissions, delegation, and audit trail

Use a fail-closed permission profile for each specialist. Tool execution must go through
`GovernedToolExecutor` to enforce the agent's tool allow-list before the shared
`ToolRegistry` is called. Delegation must go through `AgentDelegator`, which validates
both identities against the 100-agent catalog, checks the sender's recipient allow-list
and maximum delegation depth, and then writes a correlated task to the persistent message
bus.

`AuditTrail` stores append-only SQLite events for allowed, denied, and failed actions.
Tool argument values are deliberately not written to the audit log; credential-shaped
detail keys are redacted. Audit events have database triggers that reject update and
delete operations.

```python
from universal_agent_harness import (
    AgentDelegator, AgentPermissionPolicy, AuditTrail,
    GovernedToolExecutor, PermissionProfile,
)

policy = AgentPermissionPolicy({
    "software-architect": PermissionProfile(
        allowed_tools=frozenset({"repo_search"}),
        allowed_agents=frozenset({"backend-engineer"}),
        max_delegation_depth=2,
    ),
    "backend-engineer": PermissionProfile(
        allowed_tools=frozenset({"read_source"}),
        allowed_agents=frozenset(),
        max_delegation_depth=0,
    ),
})
audit = AuditTrail(".agent_fabric/governance.sqlite3")
governed_tools = GovernedToolExecutor(tool_registry, policy, audit)
delegator = AgentDelegator(agent_registry, policy, message_bus, audit)

# Tool calls and task delegation must use these governed entry points.
```

This is an application-level policy layer, not a distributed identity provider,
cryptographic tamper-proof ledger, or operating-system sandbox. Keep profiles
minimal, keep approval gates on external side effects, and protect the SQLite
database with appropriate filesystem permissions. Agent profiles do not create
independent trained models; model/provider capacity is still shared by the runtime.


## Native runtime governance

Per-agent permissions can now be enforced by the core `AgentRuntime`, rather than
relying on callers to remember to wrap each tool invocation. Supply both an
`AgentPermissionPolicy` and an `AuditTrail`, then identify the calling specialist
on every request:

```python
from universal_agent_harness import (
    AgentPermissionPolicy, AgentRequest, AgentRuntime, AuditTrail,
    PermissionProfile, ProviderRegistry, ToolRegistry,
)

policy = AgentPermissionPolicy({
    "software-architect": PermissionProfile(
        allowed_tools=frozenset({"repo_search"}),
    ),
})
runtime = AgentRuntime(
    providers=ProviderRegistry(),
    tools=ToolRegistry(),
    permission_policy=policy,
    audit_trail=AuditTrail(".agent_fabric/governance.sqlite3"),
)
request = AgentRequest(
    provider="groq", model="configured-model", messages=(),
    agent_id="software-architect", correlation_id="work-123",
)
# await runtime.run(request)
```

When governance is enabled, a missing or unknown agent identity fails closed.
Only tools in that agent's allow-list are advertised to the model. A model-requested
tool outside the allow-list is rejected before the handler can run, and decisions
are written to the audit trail. Configure policy and audit together; partial
configuration is rejected. Existing ungovened runtime usage remains supported for
backward compatibility, so production deployments should explicitly enable governance.

## Plugin and connector adapter boundary

`PluginAdapterRegistry` provides an explicit registration and mount boundary for
connector adapters. Adapters implement `ToolAdapter` and register narrowly scoped
functions into a staging registry. The staged set is merged atomically into the
shared tool registry; duplicate tool names and repeated mounts are rejected.

```python
from universal_agent_harness import PluginAdapterRegistry, ToolRegistry

tools = ToolRegistry()
adapters = PluginAdapterRegistry(tools)
adapters.register(my_github_adapter)  # explicit allow-list registration
mounted_tools = adapters.mount("github-readonly")  # deliberate activation
```

The core defines the adapter contract only. It does not automatically connect to
GitHub, browsers, databases, or third-party accounts, and it does not store connector
credentials. Each real adapter must be authenticated through a secure credential provider,
permission-scoped, and tested independently before activation.


## Read-only GitHub connector and 100-agent permission map

The optional `GitHubReadOnlyAdapter` is bound to one configured `owner/repository`
and exposes `github_repo_metadata`, `github_read_file`, `github_list_issues`, and `github_list_pull_requests`. It uses GitHub's
REST API over HTTPS with GET requests only. Public repositories work without a
token; private repository access requires `GITHUB_TOKEN` in the host environment
or an injected credential provider. Credentials are never stored in the repository,
included in tool results, or written to audit details. File reads are limited to
safe repository-relative UTF-8 paths and a 1 MB response limit. Issue and pull-request listings accept only `open`, `closed`, or `all` states and a bounded page size of 1–100; issue results exclude pull-request duplicates.

```python
from universal_agent_harness import (
    GitHubReadOnlyAdapter, PluginAdapterRegistry, ToolRegistry,
    load_agent_permission_policy,
)

tools = ToolRegistry()
adapters = PluginAdapterRegistry(tools)
adapters.register(GitHubReadOnlyAdapter("owner/repository"))
adapters.mount("github-readonly")

policy = load_agent_permission_policy()
# Pass policy + an AuditTrail to AgentRuntime to enforce the catalog grants.
```

`config/agent-permissions.json` contains an explicit record for each of the
100 catalog agents. Tool grants are least-privilege: most agents receive no
GitHub tools; selected engineering, security, research, and stewardship roles
receive only the read operations they need. Seven engineering, release, and security roles also receive issue and pull-request listing access. Delegation is disabled by default.
The loader rejects missing/unknown agent records and unknown tool names rather
than silently broadening access. The configuration grants no write, issue
mutation, pull-request mutation, merge, shell, or arbitrary network capability.

This is a real adapter implementation, but it is not automatically mounted and
does not establish a live authenticated connection until the host configures
credentials and explicitly mounts it. Browser and database adapters remain
separate future integrations.


## Read-only SQLite connector

The ReadOnlySQLiteAdapter binds to one SQLite database file selected by the host. It exposes only database_read_query, accepts SQL bind parameters separately, opens the database in SQLite read-only URI mode, enables query_only, and installs a SQLite authorizer that rejects mutation, schema changes, attachment, and PRAGMA actions. Results are bounded by a configurable maximum row count (default 500, hard maximum 10,000). Only three data-oriented specialist profiles currently receive this tool.

This is an application tool, not a general SQL console. Keep the database file protected by OS permissions and use a database/file containing only the data the agent may see. The adapter does not implement row-level tenant isolation; do not point it at multi-tenant production data without an additional tenant-scoped database boundary.


## Credential source

EnvironmentCredentialProvider reads a single explicitly named environment variable on demand and returns no value when it is unset. GitHubReadOnlyAdapter uses GITHUB_TOKEN through this provider by default; tests and deployments may inject another callable provider. Secret values are not written to config files, tool outputs, or adapter logs. Configure credentials in the host's secret/environment manager, never in source control.

## Dynamic multi-agent collaboration

The dynamic collaboration layer extends the DAG orchestrator instead of replacing it.
`AgentCapabilityMatcher` ranks specialists from the canonical 100-agent registry using
declared domains, missions, and specialist/shared skills. Ranking is deterministic and
returns explainable matched capabilities; it is a recommendation layer, not a claim that
a model has independently verified expertise.

`DynamicWorkflowPlanner` can include those capability matches in its planning context.
A separate reviewer agent can be required with `require_review=True`; the reviewer must
return a strict approval verdict and findings before the plan is returned. Rejected or
malformed reviews fail closed. Planning and review decisions can be written to the
append-only audit trail.

The orchestrator can additionally enforce delegation policy before any specialist runs:

```python
from universal_agent_harness import (
    AgentOrchestrator, AgentPermissionPolicy, AuditTrail, PermissionProfile,
)

policy = AgentPermissionPolicy({
    "software-architect": PermissionProfile(
        allowed_agents=frozenset({"backend-engineer", "qa-engineer"}),
        max_delegation_depth=1,
    ),
})
audit = AuditTrail(".agent_fabric/governance.sqlite3")
orchestrator = AgentOrchestrator(
    agent_service=agent_service,
    message_bus=message_bus,
    permission_policy=policy,
    audit_trail=audit,
    delegating_agent="software-architect",
)
# A plan is rejected before execution if any target specialist is not allow-listed.
```

Governed orchestration requires both the policy and audit trail plus an explicit
delegating agent. Each planned delegation is checked before work starts, and step
success/failure is audited with the workflow correlation ID. Existing callers that do
not configure governance retain backward-compatible behavior. Plan review is an
independent model pass, not a substitute for human approval of external side effects;
tool-level approval and allow-lists remain mandatory.

### Iterative specialist work review

`AgentWorkReviewLoop` adds a bounded worker → independent reviewer → revision cycle for a single specialist deliverable. The reviewer must return strict JSON with an approval boolean, findings, and revision instructions. Rejected work is sent back to the worker with the review feedback; malformed review output fails closed. The default budget is three iterations and the hard maximum is five. If the budget is exhausted, the result is explicitly returned with `approved=False` and the remaining findings; callers must not treat it as accepted. Each review verdict and execution failure can be recorded in the append-only audit trail with a correlation ID.

This loop is a quality-control primitive, not a security sandbox: the configured worker still has only the tools and permissions granted by its `AgentRuntime`. Keep write-capable or external side-effect tools behind existing allow-lists and human approval gates. The reviewer is instructed not to execute tools or modify the artifact.


## Dynamic agent teams and consensus

DynamicAgentTeamEngine forms a bounded team by matching the objective and role-specific
capabilities against the registered specialist catalog. The default team has an architect,
implementer, security reviewer, and QA reviewer; each role receives a distinct registered
agent. Team size is capped at six and team formation is deterministic for a given catalog.

build_consensus() gathers independent structured approve/reject/abstain votes with a
configurable concurrency ceiling. A quorum and supermajority threshold are both required.
A tie, insufficient quorum, or split vote returns outcome="no_consensus" rather than
forcing a decision. The result preserves each agent's rationale and attributed evidence.
Evidence is not independently verified by the aggregation layer, and consensus is not a
truth oracle or a replacement for human approval.

When governance is configured, both the permission policy and audit trail are required.
Every team delegation is checked before any vote is requested; one denied member blocks
the entire consensus operation. Team formation, delegation decisions, vote failures, and
the final consensus outcome can be audited under the team's correlation ID. The engine
does not grant tools to team members or bypass the permissions already enforced by
AgentRuntime.


## Agent team execution and negotiated release gate

AgentTeamExecutionEngine turns a formed four-role team into a real DAG executed by
the existing AgentOrchestrator and persistent message bus. The architect creates the
design; the implementer depends on that result; security and QA review the implementation
in parallel. The orchestrator retains its existing checkpointing, retry, timeout,
correlation, and delegation-governance behavior.

After the DAG completes, all team members independently vote on release readiness.
A split or tied decision triggers up to two additional negotiation rounds by default
(hard maximum three). Each voter receives the previous attributed positions and is asked
to reconsider against the workflow evidence, not to follow a majority. If the budget is
exhausted without an approval consensus, approved remains false. A reject consensus
also remains unapproved. No release or deployment side effect is performed by this
engine; callers must keep publishing and deployment behind separate human approval gates.

AgentTeamExecutionResult exposes the workflow outputs, final consensus, negotiation
round count, and explicit approved boolean. Workflow outputs are bounded before being
included in the voting context. The same team correlation ID links workflow messages,
votes, and audit events.


## Autonomous agent recovery and self-correction

`AgentRecoveryEngine` can recover a single failed workflow step when the failure
is a known transient timeout or transport error. It ranks registered specialists
against the failed task, excludes the failed agent and the two reviewers, and
tries alternate specialists within a hard maximum of three attempts. It restores
the caller-supplied dependency checkpoint outputs into the recovery prompt and
keeps the original step ID and correlation ID.

Recovery is fail-closed: permission denials, validation errors, malformed
artifacts, and unknown failures are not retried. When governance is enabled,
the recovery specialist and both reviewers must be explicitly allow-listed
through the existing delegation policy; every decision is audited. After an
alternate specialist returns an artifact, separate Security and QA reviewers
must each return strict JSON approval. A rejection or malformed review leaves
the recovered artifact unapproved. This component does not deploy, publish, or
perform external release side effects; callers must still use the existing
human release approval boundary.

```python
from universal_agent_harness import AgentRecoveryEngine

recovery = AgentRecoveryEngine(
    agent_service=agents,
    registry=registry,
    permission_policy=policy,
    audit_trail=audit,
    delegating_agent="software-architect",
)
result = await recovery.recover_step(
    failed_step,
    objective="Build a secure API",
    failure=TimeoutError("provider timed out"),
    dependency_results=completed_checkpoint_outputs,
    security_reviewer="security-engineer",
    qa_reviewer="qa-engineer",
    max_attempts=2,
    correlation_id=workflow_correlation_id,
)
if result.approved:
    # Continue only through the separately governed release gate.
    ...
```

Recovery is a bounded single-step primitive, not an automatic workflow-wide
resume scheduler. The caller remains responsible for replacing the failed
checkpoint result, rerunning downstream dependent steps, and invoking the
existing team consensus/release gate after recovery.


### Checkpoint-aware recovery and DAG resume

The recovery engine can be connected directly to `AgentOrchestrator` through
`recover_and_resume()`. It reads the existing persistent workflow checkpoint,
requires exactly one failed step, verifies the saved workflow/plan/objective and
requires all dependencies of that step to have completed. Only checkpointed
timeout and transport failures are eligible.

After an alternate specialist produces an artifact, independent Security and QA
revalidation must both approve it. The orchestrator then writes the recovered
artifact and actual alternate-agent identity to the original step checkpoint,
marks that checkpoint with the explicit `recovered` marker, and resumes the
same workflow using the original plan and correlation ID. Completed upstream
steps are reused; pending downstream DAG steps execute normally. The recovered
step is not executed a second time.

If recovery or either review rejects, the checkpoint remains failed and no
downstream step is resumed. A checkpoint with multiple failed steps, missing
dependencies, a mismatched plan/objective, or a non-retryable failure is rejected
without attempting automatic recovery. Recovery remains a bounded single-failed-
step operation; callers must resolve multiple simultaneous failures separately.

```python
result = await orchestrator.recover_and_resume(
    plan,
    objective="Build a secure API",
    correlation_id=workflow_correlation_id,
    recovery_engine=recovery_engine,
    security_reviewer="security-architect",
    qa_reviewer="qa-engineer",
)
if result.resumed and result.workflow is not None:
    # Continue through the separately governed release/consensus gate.
    ...
```

## Autonomous agent memory and validated learning

`AgentMemoryLearningEngine` adds a bounded, SQLite-backed memory layer without
training model weights or automatically changing agent behavior. It separates
execution episodes from reusable lessons:

- Episodes capture the objective, participating agent IDs, outcome, concise
  summary, correlation ID, validation state, and structured evidence.
- Only an explicitly validated successful episode can become a learning candidate.
  Failed or unvalidated work cannot be promoted.
- A candidate remains invisible to retrieval until two distinct reviewers approve
  it. The author cannot approve their own lesson; duplicate reviewer votes fail.
- Approved lessons retain their source episode, author, reviewer identities,
  tenant, project, and domain. Episodes and approved lessons are append-only.
- Retrieval uses deterministic keyword overlap, a bounded result count, and a
  bounded context budget. Results are scoped by exact tenant and project.
- Credential-shaped evidence keys are redacted before persistence. Governance,
  when configured, requires explicit `memory:read`, `memory:write`, and
  `memory:promote` tool grants; access decisions can be recorded in the existing
  append-only audit trail.

```python
from universal_agent_harness import AgentMemoryLearningEngine, AuditTrail

memory = AgentMemoryLearningEngine(
    ".agent_fabric/memory.sqlite3",
    audit_trail=AuditTrail(".agent_fabric/governance.sqlite3"),
)

episode = memory.record_episode(
    actor="backend-engineer",
    tenant_id="acme",
    project_id="payments-api",
    correlation_id="workflow-42",
    objective="Harden refresh-token rotation",
    agent_ids=("backend-engineer", "security-architect"),
    outcome="success",
    summary="Rotation and expiry checks passed independent validation.",
    evidence=({"check": "refresh-token-reuse", "result": "blocked"},),
    validated=True,
)

candidate = memory.propose_lesson(
    actor="backend-engineer",
    episode_id=episode.episode_id,
    tenant_id="acme",
    project_id="payments-api",
    title="Reject refresh-token reuse",
    lesson="Rotate refresh tokens after use and reject a reused token family.",
    domain="application-security",
)

memory.approve_lesson(
    reviewer="security-architect",
    candidate_id=candidate.candidate_id,
    tenant_id="acme",
    project_id="payments-api",
)
lesson = memory.approve_lesson(
    reviewer="qa-engineer",
    candidate_id=candidate.candidate_id,
    tenant_id="acme",
    project_id="payments-api",
)
relevant = memory.search_lessons(
    "refresh token reuse",
    actor="backend-engineer",
    tenant_id="acme",
    project_id="payments-api",
)
```

The engine does not execute retrieved lessons, treat them as system instructions,
or modify model weights. Applications should inject returned lessons as
untrusted contextual hints and continue enforcing their normal tool permissions,
review gates, and tenant identity boundary. This SQLite implementation provides
application-level tenant/project filtering, not a hardened multi-tenant database
service or cryptographic tamper-proof storage.


## Distributed runtime host

The optional host bridge connects customer-controlled Python execution nodes to the existing Universal Agent Fabric Supabase project. It supports Ed25519 host enrollment, signed heartbeats, and leased task execution without adding cloud resources.

Install and test:

```bash
python -m pip install -e ".[dev,host]"
python -m pytest
```

Copy `config/runtime-host.env.example` to a private local environment file, provide a current Supabase user access JWT and the project publishable key, then enroll:

```bash
python -m universal_agent_harness.host_cli enroll
python -m universal_agent_harness.host_cli watch --interval 30
```

See [Distributed Runtime Host](docs/architecture/distributed-runtime-host.md) for enrollment, key handling, task-worker integration, and limitations. The host private key stays on the machine; never commit it or use a service-role key as the user JWT.
