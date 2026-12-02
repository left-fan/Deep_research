"""Boundary adapter for an existing ChatTongyi (or compatible) client.

Creating the client and any priced/retried network wrappers is the caller's
responsibility. Importing this module never imports an SDK or reads secrets.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Protocol

from .runner import ModelReply


class ChatClient(Protocol):
    def invoke(self, messages: list[dict[str, str]]) -> Any: ...


class TongyiModel:
    def __init__(self, client: ChatClient):
        self.client = client

    def __call__(self, messages: list[dict[str, str]]) -> ModelReply:
        message = self.client.invoke(deepcopy(messages))
        content = message.content
        if isinstance(content, list):
            parts = []
            for block in content:
                if (
                    not isinstance(block, dict)
                    or block.get("type") != "text"
                    or not isinstance(block.get("text"), str)
                ):
                    raise TypeError("research model must return text-only content")
                parts.append(block["text"])
            content = "\n".join(parts)
        if not isinstance(content, str):
            raise TypeError("research model must return string content")
        usage = getattr(message, "usage_metadata", None)
        if usage is None:
            metadata = getattr(message, "response_metadata", None) or {}
            usage = metadata.get("token_usage")
        if usage is not None and not isinstance(usage, dict):
            raise TypeError("token usage must be a mapping or absent")
        return ModelReply(content, deepcopy(usage))
