from __future__ import annotations

import json
import os
from typing import Any, Protocol

import litellm


class SamplerConfig(Protocol):
    model_name: str
    endpoint: str
    temperature: float
    max_tokens: int
    timeout_seconds: float


class LiteLLM:
    """Adapter between Grox's sampler API and LiteLLM chat completions."""

    def __init__(self, config: SamplerConfig):
        self.config = config

    async def sample(
        self,
        messages: list[dict[str, Any]],
        conversation_id: str | None = None,
        json_schema: str | None = None,
        **kwargs: Any,
    ) -> str:
        if self.config.model_name.startswith("xai/") and not os.getenv("XAI_API_KEY"):
            raise RuntimeError(
                "XAI_API_KEY is not set. Export your xAI API key before running Grox."
            )

        request: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "timeout": self.config.timeout_seconds,
        }
        if self.config.endpoint:
            request["api_base"] = self.config.endpoint
        if json_schema:
            request["response_format"] = self._response_format(json_schema)
        request.update(kwargs)

        response = await litellm.acompletion(**request)
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LiteLLM returned an empty text response")
        return content

    @staticmethod
    def _response_format(json_schema: str) -> dict[str, Any]:
        try:
            schema = json.loads(json_schema)
        except json.JSONDecodeError as error:
            raise ValueError("json_schema must contain valid JSON") from error

        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema.get("title", "grox_response"),
                "schema": schema,
                "strict": True,
            },
        }
