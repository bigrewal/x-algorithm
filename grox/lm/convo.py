from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    HUMAN = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Role
    content: list[str] = Field(default_factory=list)
    separator: str = "\n"

    def as_text(self) -> str:
        return self.separator.join(self.content)


class Conversation(BaseModel):
    model_config = ConfigDict(extra="allow")

    conversation_id: str
    messages: list[Message] = Field(default_factory=list)

    def interleave(self) -> list[dict[str, Any]]:
        return [
            {"role": message.role.value, "content": message.as_text()}
            for message in self.messages
        ]

    def interleaveToEapi(self) -> list[dict[str, Any]]:
        return self.interleave()
