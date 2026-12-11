"""Signed runtime-host enrollment and task-lease client for the Universal Agent Fabric.

The host keeps its Ed25519 private key locally. The Fabric API remains the
source of truth for enrollment, heartbeat admission, and task leases.
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
import secrets
import stat
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping


class FabricAPIError(RuntimeError):
    """A non-success response from the configured Fabric API."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        super().__init__(f"Fabric API returned HTTP {status_code}: {message}")


class TaskLeaseLost(RuntimeError):
    """The worker no longer owns the task lease and must stop execution."""


def canonical_json(value: Any) -> str:
    """Match the Fabric API's recursively key-sorted JSON representation."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _ed25519():
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError as exc:
        raise RuntimeError(
            "Ed25519 host identity requires the optional 'host' extra: "
            "python -m pip install -e '.[host]'"
        ) from exc
    return Ed25519PrivateKey


class HostIdentity:
    """A local Ed25519 host key; private material is never returned or logged."""

    def __init__(self, private_key: Any, *, key_id: str) -> None:
        if not isinstance(key_id, str) or not key_id.strip() or len(key_id) > 80:
            raise ValueError("key_id must contain 1-80 non-whitespace characters")
        self._private_key = private_key
        self.key_id = key_id.strip()

    @classmethod
    def generate(cls, *, key_id: str) -> "HostIdentity":
        return cls(_ed25519().generate(), key_id=key_id)

    @classmethod
    def from_private_bytes(cls, private_bytes: bytes, *, key_id: str) -> "HostIdentity":
        if len(private_bytes) != 32:
            raise ValueError("Ed25519 private key must be exactly 32 bytes")
        return cls(_ed25519().from_private_bytes(private_bytes), key_id=key_id)

    @classmethod
    def load_or_create(cls, path: str | Path, *, key_id: str) -> "HostIdentity":
        """Load a base64 raw private key or create it once without overwriting."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            encoded = target.read_text(encoding="ascii").strip()
            try:
                private_bytes = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise ValueError("host private-key file is not valid Base64") from exc
            return cls.from_private_bytes(private_bytes, key_id=key_id)

        identity = cls.generate(key_id=key_id)
        encoded = base64.b64encode(identity.private_bytes()).decode("ascii") + "\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        descriptor = os.open(target, flags, 0o600)
        try:
            with os.fdopen(descriptor, "w", encoding="ascii") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            try:
                target.unlink()
            except OSError:
                pass
            raise
        try:
            os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            # Windows ACLs, not POSIX mode bits, govern access on Windows.
            pass
        return identity

    def private_bytes(self) -> bytes:
        from cryptography.hazmat.primitives import serialization
        return self._private_key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )

    @property
    def public_key_base64(self) -> str:
        from cryptography.hazmat.primitives import serialization
        raw = self._private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return base64.b64encode(raw).decode("ascii")

    @property
    def fingerprint_sha256(self) -> str:
        from cryptography.hazmat.primitives import serialization
        import hashlib
        raw = self._private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return hashlib.sha256(raw).hexdigest()

    def sign_bytes(self, payload: bytes) -> str:
        return base64.b64encode(self._private_key.sign(payload)).decode("ascii")

    def sign_json(self, payload: Mapping[str, Any]) -> str:
        return self.sign_bytes(canonical_json(payload).encode("utf-8"))

    def __repr__(self) -> str:
        return f"HostIdentity(key_id={self.key_id!r}, fingerprint_sha256={self.fingerprint_sha256!r})"


@dataclass(frozen=True, slots=True)
class HostEnrollment:
    host_id: str
    trust_anchor_id: str
    challenge_id: str
    challenge: str
    issued_at: str
    host_runtime_id: str
    key_id: str
    display_name: str
    runtime_version: str
    gateway_version: str
    protocol_version: str
    expires_at: str
    fingerprint_sha256: str
    signing_payload: Mapping[str, Any] = field(repr=False)
    signing_payload_canonical_json: str = field(repr=False)

    @classmethod
    def from_response(
        cls, value: Mapping[str, Any], *, display_name: str = "",
        runtime_version: str = "3.1.0", gateway_version: str = "2.1.0",
        protocol_version: str = "1.0",
    ) -> "HostEnrollment":
        required = (
            "host_id", "trust_anchor_id", "challenge_id", "challenge", "host_runtime_id",
            "status", "fingerprint_sha256", "expires_at", "signing_payload",
            "signing_payload_canonical_json",
        )
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"enrollment response is missing fields: {', '.join(missing)}")
        if value["status"] != "pending_verification":
            raise ValueError("host enrollment did not enter pending_verification")
        payload = value["signing_payload"]
        if not isinstance(payload, Mapping):
            raise ValueError("enrollment signing_payload must be an object")
        canonical = canonical_json(payload)
        if canonical != value["signing_payload_canonical_json"]:
            raise ValueError("enrollment canonical JSON does not match its signing payload")
        return cls(
            host_id=str(value["host_id"]),
            trust_anchor_id=str(value["trust_anchor_id"]),
            challenge_id=str(value["challenge_id"]),
            challenge=str(value["challenge"]),
            issued_at=str(payload["issued_at"]),
            host_runtime_id=str(value["host_runtime_id"]),
            key_id=str(payload["key_id"]),
            display_name=str(payload.get("display_name", "")),
            runtime_version=str(payload.get("runtime_version", "3.1.0")),
            gateway_version=str(payload.get("gateway_version", "2.1.0")),
            protocol_version=str(payload.get("protocol_version", "1.0")),
            expires_at=str(value["expires_at"]),
            fingerprint_sha256=str(value["fingerprint_sha256"]),
            signing_payload=dict(payload),
            signing_payload_canonical_json=canonical,
        )

    def state_dict(self) -> dict[str, str]:
        """Persist only public enrollment identifiers, never challenge or key data."""
        return {
            "host_id": self.host_id,
            "trust_anchor_id": self.trust_anchor_id,
            "host_runtime_id": self.host_runtime_id,
            "key_id": self.key_id,
            "display_name": self.display_name,
            "runtime_version": self.runtime_version,
            "gateway_version": self.gateway_version,
            "protocol_version": self.protocol_version,
            "fingerprint_sha256": self.fingerprint_sha256,
        }

    @classmethod
    def from_state_dict(cls, value: Mapping[str, Any]) -> "HostEnrollment":
        required = (
            "host_id", "trust_anchor_id", "host_runtime_id", "key_id",
            "runtime_version", "gateway_version", "protocol_version",
        )
        missing = [key for key in required if not value.get(key)]
        if missing:
            raise ValueError(f"host state is missing fields: {', '.join(missing)}")
        return cls(
            host_id=str(value["host_id"]),
            trust_anchor_id=str(value["trust_anchor_id"]),
            challenge_id="",
            challenge="",
            issued_at="",
            host_runtime_id=str(value["host_runtime_id"]),
            key_id=str(value["key_id"]),
            display_name=str(value.get("display_name", "")),
            runtime_version=str(value["runtime_version"]),
            gateway_version=str(value["gateway_version"]),
            protocol_version=str(value["protocol_version"]),
            expires_at="",
            fingerprint_sha256=str(value.get("fingerprint_sha256", "")),
            signing_payload={},
            signing_payload_canonical_json="",
        )


@dataclass(frozen=True, slots=True)
class TaskLease:
    task_id: str
    lease_token: str
    lease_expires_at: str
    input_payload: Mapping[str, Any]


class FabricHostClient:
    """Small stdlib HTTP client for the existing Supabase Fabric API."""

    def __init__(
        self,
        *,
        project_url: str,
        publishable_key: str,
        workspace_id: str,
        access_token: str | None = None,
        timeout: float = 15.0,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        if not project_url.startswith("https://"):
            raise ValueError("project_url must use HTTPS")
        if not publishable_key.strip() or not workspace_id.strip():
            raise ValueError("publishable_key and workspace_id are required")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.project_url = project_url.rstrip("/")
        self.publishable_key = publishable_key
        self.workspace_id = workspace_id
        self.access_token = access_token
        self.timeout = timeout
        self._opener = opener or urllib.request.urlopen

    def _request(
        self, method: str, path: str, payload: Mapping[str, Any], *, authenticated: bool
    ) -> dict[str, Any]:
        if authenticated and not self.access_token:
            raise ValueError("SUPABASE_ACCESS_TOKEN is required for this operation")
        url = f"{self.project_url}/functions/v1/fabric-api{path}"
        headers = {
            "apikey": self.publishable_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if authenticated:
            headers["Authorization"] = f"Bearer {self.access_token}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method=method,
        )
        try:
            response = self._opener(request, timeout=self.timeout)
            with response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
                message = str(body.get("error", "request rejected"))
            except Exception:
                message = "request rejected"
            raise FabricAPIError(exc.code, message) from None
        except urllib.error.URLError as exc:
            raise ConnectionError("could not reach the Supabase Fabric API") from exc
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FabricAPIError(502, "Fabric API returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise FabricAPIError(502, "Fabric API returned an invalid response")
        return value

    def enroll(
        self,
        identity: HostIdentity,
        *,
        host_runtime_id: str,
        display_name: str,
        runtime_version: str = "3.1.0",
        gateway_version: str = "2.1.0",
        protocol_version: str = "1.0",
    ) -> HostEnrollment:
        body = {
            "host_runtime_id": host_runtime_id,
            "display_name": display_name,
            "key_id": identity.key_id,
            "protocol_version": protocol_version,
            "runtime_version": runtime_version,
            "gateway_version": gateway_version,
            "public_key_base64": identity.public_key_base64,
        }
        path = f"/v1/workspaces/{self.workspace_id}/runtime/hosts/enroll"
        response = self._request("POST", path, body, authenticated=True)
        enrollment = HostEnrollment.from_response(
            response.get("enrollment", {}), display_name=display_name,
            runtime_version=runtime_version, gateway_version=gateway_version,
            protocol_version=protocol_version,
        )
        if enrollment.fingerprint_sha256 != identity.fingerprint_sha256:
            raise ValueError("server enrollment fingerprint does not match the local public key")
        if enrollment.host_runtime_id != host_runtime_id:
            raise ValueError("server enrollment returned a different host_runtime_id")
        return enrollment

    def verify_enrollment(
        self, identity: HostIdentity, enrollment: HostEnrollment
    ) -> dict[str, Any]:
        if identity.key_id != enrollment.key_id or identity.fingerprint_sha256 != enrollment.fingerprint_sha256:
            raise ValueError("local host identity does not match the enrollment trust anchor")
        if canonical_json(enrollment.signing_payload) != enrollment.signing_payload_canonical_json:
            raise ValueError("enrollment signing payload changed after receipt")
        body = {
            "challenge_id": enrollment.challenge_id,
            "challenge": enrollment.challenge,
            "signature": identity.sign_bytes(
                enrollment.signing_payload_canonical_json.encode("utf-8")
            ),
            "issued_at": enrollment.issued_at,
        }
        path = (
            f"/v1/workspaces/{self.workspace_id}/runtime/hosts/"
            f"{enrollment.host_id}/verify"
        )
        return self._request("POST", path, body, authenticated=True)

    def heartbeat(
        self, identity: HostIdentity, enrollment: HostEnrollment
    ) -> dict[str, Any]:
        if identity.key_id != enrollment.key_id or identity.fingerprint_sha256 != enrollment.fingerprint_sha256:
            raise ValueError("local host identity does not match the enrollment trust anchor")
        nonce = base64.b64encode(secrets.token_bytes(32)).decode("ascii")
        sent_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        signed_payload = {
            "protocol": "uar-host-heartbeat-v1",
            "purpose": "host_heartbeat",
            "workspace_id": self.workspace_id,
            "host_id": enrollment.host_id,
            "trust_anchor_id": enrollment.trust_anchor_id,
            "key_id": identity.key_id,
            "host_runtime_id": enrollment.host_runtime_id,
            "nonce": nonce,
            "sent_at": sent_at,
            "runtime_version": enrollment.runtime_version,
            "gateway_version": enrollment.gateway_version,
            "protocol_version": enrollment.protocol_version,
        }
        body = {
            "key_id": identity.key_id,
            "nonce": nonce,
            "sent_at": sent_at,
            "runtime_version": enrollment.runtime_version,
            "gateway_version": enrollment.gateway_version,
            "protocol_version": enrollment.protocol_version,
            "signature": identity.sign_json(signed_payload),
        }
        path = (
            f"/v1/workspaces/{self.workspace_id}/runtime/hosts/"
            f"{enrollment.host_id}/heartbeat"
        )
        return self._request("POST", path, body, authenticated=False)

    def claim_task(self, *, agent_id: str, lease_seconds: int = 120) -> TaskLease | None:
        if not 15 <= lease_seconds <= 900:
            raise ValueError("lease_seconds must be between 15 and 900")
        path = f"/v1/workspaces/{self.workspace_id}/claim"
        response = self._request(
            "POST", path, {"agent_id": agent_id, "lease_seconds": lease_seconds},
            authenticated=True,
        )
        claim = response.get("claim")
        if claim is None:
            return None
        if not isinstance(claim, Mapping):
            raise FabricAPIError(502, "Fabric API returned an invalid task claim")
        return TaskLease(
            task_id=str(claim["claimed_task_id"]),
            lease_token=str(claim["lease_token"]),
            lease_expires_at=str(claim["lease_expires_at"]),
            input_payload=dict(claim.get("input_payload") or {}),
        )

    def heartbeat_task(
        self, lease: TaskLease, *, agent_id: str, lease_seconds: int = 120
    ) -> bool:
        path = f"/v1/tasks/{lease.task_id}/heartbeat"
        response = self._request(
            "POST", path,
            {"agent_id": agent_id, "lease_token": lease.lease_token, "lease_seconds": lease_seconds},
            authenticated=True,
        )
        return response.get("renewed") is True

    def complete_task(
        self,
        lease: TaskLease,
        *,
        agent_id: str,
        succeeded: bool,
        output_payload: Mapping[str, Any] | None = None,
        error_message: str | None = None,
    ) -> bool:
        path = f"/v1/tasks/{lease.task_id}/complete"
        response = self._request(
            "POST", path,
            {
                "agent_id": agent_id,
                "lease_token": lease.lease_token,
                "succeeded": succeeded,
                "output_payload": dict(output_payload or {}),
                "error_message": error_message,
            },
            authenticated=True,
        )
        return response.get("completed") is True


TaskExecutor = Callable[[TaskLease], Any | Awaitable[Any]]


class FabricTaskWorker:
    """Execute one leased Fabric task at a time with periodic lease renewal."""

    def __init__(
        self,
        client: FabricHostClient,
        *,
        agent_id: str,
        executor: TaskExecutor,
        lease_seconds: int = 120,
        heartbeat_interval: float = 30.0,
    ) -> None:
        if not agent_id.strip():
            raise ValueError("agent_id is required")
        if not 15 <= lease_seconds <= 900:
            raise ValueError("lease_seconds must be between 15 and 900")
        if heartbeat_interval <= 0 or heartbeat_interval >= lease_seconds:
            raise ValueError("heartbeat_interval must be positive and shorter than the lease")
        self.client = client
        self.agent_id = agent_id
        self.executor = executor
        self.lease_seconds = lease_seconds
        self.heartbeat_interval = heartbeat_interval

    async def _execute_with_renewal(self, lease: TaskLease) -> Mapping[str, Any]:
        async def invoke() -> Any:
            result = self.executor(lease)
            if inspect.isawaitable(result):
                result = await result
            return result

        task = asyncio.create_task(invoke())
        try:
            while True:
                try:
                    result = await asyncio.wait_for(
                        asyncio.shield(task), timeout=self.heartbeat_interval
                    )
                    break
                except asyncio.TimeoutError:
                    renewed = await asyncio.to_thread(
                        self.client.heartbeat_task,
                        lease,
                        agent_id=self.agent_id,
                        lease_seconds=self.lease_seconds,
                    )
                    if not renewed:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        raise TaskLeaseLost("task lease was lost during execution")
            if result is None:
                return {}
            if not isinstance(result, Mapping):
                result = {"result": result}
            # Fail before completion if the executor returned non-JSON data.
            json.dumps(result, ensure_ascii=False)
            return dict(result)
        except BaseException:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            raise

    async def run_once(self) -> bool:
        lease = await asyncio.to_thread(
            self.client.claim_task, agent_id=self.agent_id, lease_seconds=self.lease_seconds
        )
        if lease is None:
            return False
        try:
            output = await self._execute_with_renewal(lease)
        except TaskLeaseLost:
            raise
        except Exception as exc:
            completed = await asyncio.to_thread(
                self.client.complete_task,
                lease,
                agent_id=self.agent_id,
                succeeded=False,
                error_message=f"{type(exc).__name__}: {str(exc)[:1500]}",
            )
            if not completed:
                raise TaskLeaseLost("task lease expired before failure could be recorded") from exc
            return True

        completed = await asyncio.to_thread(
            self.client.complete_task,
            lease,
            agent_id=self.agent_id,
            succeeded=True,
            output_payload=output,
        )
        if not completed:
            raise TaskLeaseLost("task lease expired before completion could be recorded")
        return True

    async def run_forever(
        self, *, idle_poll_seconds: float = 5.0, stop_event: asyncio.Event | None = None
    ) -> None:
        if idle_poll_seconds <= 0:
            raise ValueError("idle_poll_seconds must be positive")
        stop = stop_event or asyncio.Event()
        while not stop.is_set():
            worked = await self.run_once()
            if not worked:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=idle_poll_seconds)
                except asyncio.TimeoutError:
                    pass
