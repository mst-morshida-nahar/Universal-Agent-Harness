# Distributed Runtime Host

This implementation connects a customer-controlled Python execution node to the
existing Universal Agent Fabric project. It does not create cloud resources.

## Existing control plane

- Supabase project: `wpmxlmyfpqyntjbvptnv`
- Project URL: `https://wpmxlmyfpqyntjbvptnv.supabase.co`
- Workspace: `Universal Agent Orchestrator`
- Workspace ID: `458a3d49-8bf8-4644-a7e4-38b9a30b1359`
- Fabric API: `/functions/v1/fabric-api`
- Existing Cloudflare supervisor: `universal-agent-supervisor`

The runtime-host tables and Fabric API routes already exist. The Python bridge
uses the current enrollment, verification, heartbeat, task-claim, lease-renewal,
and task-completion endpoints. It does not alter the database schema or deploy
a new Worker. The existing Cloudflare Supervisor Worker is left untouched and
is not yet called directly by this first host-bridge milestone.

## Install

Python 3.11 or newer is required.

```bash
python -m pip install -e ".[host]"
```

For development and tests:

```bash
python -m pip install -e ".[dev,host]"
python -m pytest
```

## Environment

Copy `config/runtime-host.env.example` to a private local environment file.
Never commit the populated file.

Required values:

- `SUPABASE_URL`: existing project URL.
- `SUPABASE_PUBLISHABLE_KEY`: publishable key from the Supabase project API settings.
- `SUPABASE_ACCESS_TOKEN`: a current user access JWT for enrollment and task operations.
  The user must be an active workspace owner or admin for enrollment.
- `SUPABASE_WORKSPACE_ID`: existing workspace ID.
- `AGENT_HOST_RUNTIME_ID`: unique stable ID for this machine.
- `AGENT_HOST_KEY_ID`: stable key label (3-80 safe characters).

Do not use the Supabase service-role key as the user access token. The private
Ed25519 host key is generated locally and is never sent to Supabase.

## Enroll this host

Load the environment variables into the current shell, then run:

```bash
python -m universal_agent_harness.host_cli enroll
```

The CLI:

1. Creates or loads the local Ed25519 key.
2. Prints the local fingerprint and requires the operator to type `ENROLL`
   before creating a remote host record.
3. Requests a five-minute enrollment challenge from the existing Fabric API.
4. Compares the local and server public-key fingerprints; a mismatch aborts.
5. Verifies key ownership with the existing API.
6. Saves only public enrollment metadata locally.
7. Sends the first signed heartbeat.

Default local files:

- Private key: `~/.universal-agent-harness/host-ed25519.key`
- Public enrollment state: `~/.universal-agent-harness/enrollment.json`

Keep the private-key file outside the repository and protect it with the
operating system's user-only file permissions/ACLs. Back it up securely if the
host identity must survive a machine rebuild. Do not copy it into GitHub,
Supabase, R2, or a model checkpoint.

## Keep the host connected

Send one heartbeat:

```bash
python -m universal_agent_harness.host_cli heartbeat
```

Keep the node online with periodic signed heartbeats:

```bash
python -m universal_agent_harness.host_cli watch --interval 30
```

The current Fabric API rejects heartbeats more frequent than five seconds and
marks hosts stale after 90 seconds without a recent heartbeat. The default
30-second interval is intentionally conservative.

## Execute queued tasks

The same client exposes the existing authenticated task lease API:

- `claim_task(agent_id=...)`
- `heartbeat_task(lease, agent_id=...)`
- `complete_task(lease, agent_id=..., succeeded=...)`

`FabricTaskWorker` accepts an application-supplied executor callback, renews
the task lease while that callback is running, and refuses to complete a task
after lease ownership is lost.

```python
import asyncio
import os

from universal_agent_harness import FabricHostClient, FabricTaskWorker

client = FabricHostClient(
    project_url=os.environ["SUPABASE_URL"],
    publishable_key=os.environ["SUPABASE_PUBLISHABLE_KEY"],
    access_token=os.environ["SUPABASE_ACCESS_TOKEN"],
    workspace_id=os.environ["SUPABASE_WORKSPACE_ID"],
)

async def execute_task(lease):
    # Connect the selected local AgentService/model route here.
    # Keep side-effecting tools behind explicit approval gates.
    return {"accepted": True, "input": dict(lease.input_payload)}

worker = FabricTaskWorker(
    client,
    agent_id=os.environ["AGENT_FABRIC_AGENT_ID"],
    executor=execute_task,
)
asyncio.run(worker.run_forever())
```

The sample executor is intentionally a placeholder. It proves the task lease
path without silently invoking a paid model or performing external side effects.
Connect a real local model/provider only after its route and tool permissions
have been configured.

## Distributed topology and limitations

Multiple customer-controlled hosts can enroll into the same workspace using
distinct host IDs and private keys. The existing Supabase queue coordinates
task leases. Each host runs its own worker process and can be stopped
independently; queued work remains in the database until an eligible agent
claims it.

- Cloudflare Workers remain the lightweight control/supervisor plane; the Free
  plan has a 10 ms CPU limit per request.
- Supabase Edge Functions remain short-lived API endpoints; the Free plan has
  a 2-second CPU limit and 150-second wall-clock limit.
- Long-running model inference and tool execution belong on an enrolled host,
  not inside an Edge Function or a free notebook session.
- Kaggle and Colab remain training/experiment environments, not permanent
  production workers.
- Supabase user access JWT expiry/refresh is not automated by this first
  bridge. Provide a fresh user JWT for enrollment and task-worker operations.
- This bridge does not certify the host, register a tool inventory, or grant
  unrestricted tool permissions. Host status `connected` means signed
  heartbeat accepted, not conformance certification.

## Zero-cost guardrails

This change adds no cloud resources, no paid API dependency, no automatic
billing, and no service-role credential. The host uses local CPU execution by
default. GPU notebooks are optional and remain outside the always-on worker
path.
