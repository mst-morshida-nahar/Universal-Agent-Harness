"""Groq Cloud adapter for the provider-neutral runtime.

Credentials are read only from GROQ_API_KEY at client construction time.
The key is never stored in source, returned, or included in exception text.
"""
from __future__ import annotations

import json
import os
from typing import Any, Mapping, Sequence

from .runtime import Message, ModelResponse, ToolCall


class MissingProviderCredentials(RuntimeError):
    """Raised when the configured provider credential is unavailable."""


class ProviderSDKMissing(RuntimeError):
    """Raised when the optional Groq SDK is not installed."""


class GroqProvider:
    """Async Groq chat-completions adapter implementing ModelProvider."""

    def __init__(self, *, client: Any) -> None:
        self._client = client

    @classmethod
    def from_environment(cls, *, env_var: str = "GROQ_API_KEY") -> "GroqProvider":
        api_key = os.environ.get(env_var)
        if not api_key:
            raise MissingProviderCredentials(
                f"Missing {env_var}. Set it in your process environment; do not commit it."
            )
        try:
            from groq import AsyncGroq
        except ImportError as exc:
            raise ProviderSDKMissing(
                'Groq SDK is optional. Install it with: pip install "universal-agent-harness[groq]"'
            ) from exc
        return cls(client=AsyncGroq(api_key=api_key))

    @staticmethod
    def _serialize_message(message: Message) -> dict[str, Any]:
        if message.role == "tool":
            return {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            }
        payload: dict[str, Any] = {"role": message.role, "content": message.content or None}
        if message.role == "assistant" and message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(
                            dict(call.arguments), ensure_ascii=False, sort_keys=True
                        ),
                    },
                }
                for call in message.tool_calls
            ]
        return payload

    @staticmethod
    def _parse_tool_arguments(value: Any) -> Mapping[str, Any]:
        if value is None:
            return {}
        if isinstance(value, Mapping):
            return dict(value)
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("Groq tool arguments must decode to a JSON object")
        return parsed

    async def complete(
        self, messages: Sequence[Message], *, model: str,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> ModelResponse:
        request: dict[str, Any] = {
            "model": model,
            "messages": [self._serialize_message(message) for message in messages],
        }
        if tools:
            request["tools"] = [dict(tool) for tool in tools]
            request["tool_choice"] = "auto"
        response = await self._client.chat.completions.create(**request)
        if not response.choices:
            raise RuntimeError("Groq returned an empty choices list")
        assistant = response.choices[0].message
        calls = tuple(
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=self._parse_tool_arguments(call.function.arguments),
            )
            for call in (assistant.tool_calls or ())
        )
        return ModelResponse(content=assistant.content, tool_calls=calls)
