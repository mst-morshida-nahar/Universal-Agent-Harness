"""CLI for enrolling and keeping a personal execution host connected to Fabric."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

from .runtime_host import FabricHostClient, HostEnrollment, HostIdentity


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"required environment variable is missing: {name}")
    return value


def _paths() -> tuple[Path, Path]:
    root = Path.home() / ".universal-agent-harness"
    key_path = Path(os.environ.get("AGENT_HOST_PRIVATE_KEY_FILE", root / "host-ed25519.key")).expanduser()
    state_path = Path(os.environ.get("AGENT_HOST_STATE_FILE", root / "enrollment.json")).expanduser()
    return key_path, state_path


def _identity(*, create: bool) -> HostIdentity:
    key_path, _ = _paths()
    key_id = os.environ.get("AGENT_HOST_KEY_ID", "personal-node-key-01")
    if create:
        return HostIdentity.load_or_create(key_path, key_id=key_id)
    if not key_path.is_file():
        raise FileNotFoundError(f"host private-key file not found: {key_path}; run 'enroll' first")
    return HostIdentity.load_or_create(key_path, key_id=key_id)


def _client(*, require_user_token: bool) -> FabricHostClient:
    publishable_key = os.environ.get("SUPABASE_PUBLISHABLE_KEY") or os.environ.get("SUPABASE_ANON_KEY")
    if not publishable_key:
        raise RuntimeError("SUPABASE_PUBLISHABLE_KEY (or SUPABASE_ANON_KEY) is required")
    return FabricHostClient(
        project_url=_required("SUPABASE_URL"),
        publishable_key=publishable_key,
        workspace_id=_required("SUPABASE_WORKSPACE_ID"),
        access_token=os.environ.get("SUPABASE_ACCESS_TOKEN") if require_user_token else None,
    )


def _save_state(enrollment: HostEnrollment) -> Path:
    _, state_path = _paths()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = state_path.with_suffix(state_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(enrollment.state_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    try:
        os.chmod(temporary, 0o600)
    except OSError:
        pass
    temporary.replace(state_path)
    return state_path


def _load_enrollment(identity: HostIdentity) -> HostEnrollment:
    _, state_path = _paths()
    if not state_path.is_file():
        raise FileNotFoundError(f"host enrollment state not found: {state_path}; run 'enroll' first")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    enrollment = HostEnrollment.from_state_dict(state)
    if identity.key_id != enrollment.key_id:
        raise RuntimeError("configured AGENT_HOST_KEY_ID does not match the enrolled host")
    if identity.fingerprint_sha256 != enrollment.fingerprint_sha256:
        raise RuntimeError("local private key does not match the enrolled host fingerprint")
    return enrollment


def command_enroll(_: argparse.Namespace) -> int:
    identity = _identity(create=True)
    client = _client(require_user_token=True)
    safe_node = re.sub(r"[^A-Za-z0-9._:-]+", "-", platform.node()).strip("-")[:80] or "personal-host"
    host_runtime_id = os.environ.get("AGENT_HOST_RUNTIME_ID", f"personal-{safe_node}")
    display_name = os.environ.get("AGENT_HOST_DISPLAY_NAME", f"Personal Host ({platform.node()})")
    enrollment = client.enroll(
        identity,
        host_runtime_id=host_runtime_id,
        display_name=display_name,
        runtime_version=os.environ.get("AGENT_HOST_RUNTIME_VERSION", "3.1.0"),
        gateway_version=os.environ.get("AGENT_HOST_GATEWAY_VERSION", "2.1.0"),
        protocol_version=os.environ.get("AGENT_HOST_PROTOCOL_VERSION", "1.0"),
    )
    print(f"Local public-key fingerprint:  {identity.fingerprint_sha256}")
    print(f"Server public-key fingerprint: {enrollment.fingerprint_sha256}")
    if identity.fingerprint_sha256 != enrollment.fingerprint_sha256:
        raise RuntimeError("fingerprint mismatch; refusing host enrollment")
    confirmation = input("Compare the fingerprints, then type ENROLL to verify this host: ").strip()
    if confirmation != "ENROLL":
        print("Enrollment verification cancelled; no heartbeat was sent.")
        return 2
    verified = client.verify_enrollment(identity, enrollment)
    if verified.get("verified") is not True:
        raise RuntimeError("Fabric API did not verify host key ownership")
    state_path = _save_state(enrollment)
    print(f"Host verified: {enrollment.host_id}")
    print(f"Enrollment state saved: {state_path}")
    heartbeat = client.heartbeat(identity, enrollment)
    print(f"Heartbeat accepted: {heartbeat.get('accepted') is True}")
    return 0


def command_heartbeat(_: argparse.Namespace) -> int:
    identity = _identity(create=False)
    enrollment = _load_enrollment(identity)
    response = _client(require_user_token=False).heartbeat(identity, enrollment)
    print(json.dumps(response, indent=2, sort_keys=True))
    return 0 if response.get("accepted") is True else 1


def command_watch(args: argparse.Namespace) -> int:
    if args.interval < 10:
        raise ValueError("heartbeat interval must be at least 10 seconds")
    print(f"Starting signed host heartbeat loop every {args.interval} seconds. Press Ctrl+C to stop.")
    try:
        while True:
            command_heartbeat(args)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nHost heartbeat loop stopped.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uah-host",
        description="Enroll and maintain a signed Universal Agent Fabric runtime host.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    enroll = commands.add_parser("enroll", help="create a local key and enroll this host")
    enroll.set_defaults(handler=command_enroll)
    heartbeat = commands.add_parser("heartbeat", help="send one signed host heartbeat")
    heartbeat.set_defaults(handler=command_heartbeat)
    watch = commands.add_parser("watch", help="send periodic signed host heartbeats")
    watch.add_argument("--interval", type=int, default=30)
    watch.set_defaults(handler=command_watch)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.handler(args)
    except Exception as exc:
        print(f"Host runtime error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
