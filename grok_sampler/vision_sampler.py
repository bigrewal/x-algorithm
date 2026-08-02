from __future__ import annotations

from grok_sampler.config import GrokModelConfig
from grok_sampler.llm import LiteLLM


class VisionSampler(LiteLLM):
    def __init__(self, config: GrokModelConfig):
        super().__init__(config)
