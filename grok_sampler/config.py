from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict


DEFAULT_XAI_MODEL = os.getenv("GROX_MODEL", "xai/grok-4.5")
DEFAULT_XAI_API_BASE = os.getenv("XAI_API_BASE", "https://api.x.ai/v1")


class GrokModelConfig(BaseModel):
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    model_name: str = DEFAULT_XAI_MODEL
    endpoint: str = DEFAULT_XAI_API_BASE
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 60.0


class EapiModelConfig(BaseModel):
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    model_name: str = DEFAULT_XAI_MODEL
    endpoint: str = DEFAULT_XAI_API_BASE
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 60.0
