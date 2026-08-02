from __future__ import annotations

from grok_sampler.config import EapiModelConfig
from grok_sampler.vision_sampler import VisionSampler


class EapiSampler(VisionSampler):
    def __init__(self, config: EapiModelConfig):
        super().__init__(config)
