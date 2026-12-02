"""Minimal secret-source abstractions; secret values are never persisted here."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EnvironmentCredentialProvider:
    """Read one named secret from the host process environment on demand."""

    variable_name: str

    def __post_init__(self) -> None:
        if not isinstance(self.variable_name, str) or not re.fullmatch(
            r"[A-Z_][A-Z0-9_]*", self.variable_name
        ):
            raise ValueError("credential environment variable name is invalid")

    def __call__(self) -> str | None:
        value = os.environ.get(self.variable_name)
        return value if value else None
