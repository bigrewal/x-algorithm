from __future__ import annotations

import os
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


DEFAULT_XAI_MODEL = os.getenv("GROX_MODEL", "xai/grok-4.5")
DEFAULT_XAI_API_BASE = os.getenv("XAI_API_BASE", "https://api.x.ai/v1")
DEFAULT_INPUT_FILE = os.getenv("GROX_INPUT_FILE", "grox/fixtures/posts.jsonl")
DEFAULT_OUTPUT_FILE = os.getenv("GROX_OUTPUT_FILE", "grox/results/results.jsonl")


class TaskGeneratorType(StrEnum):
    LOCAL_JSONL = "local_jsonl"


class ModelName(StrEnum):
    VLM_PRIMARY = "vlm_primary"
    VLM_PRIMARY_CRITICAL = "vlm_primary_critical"
    VLM_MINI_CRITICAL = "vlm_mini_critical"
    VLM_SAFETY = "vlm_safety"
    EAPI_REASONING = "eapi_reasoning"
    EAPI_REASONING_INTERNAL = "eapi_reasoning_internal"


class _BaseConfig(BaseModel):
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)


class LoggingConfig(_BaseConfig):
    level: str = "INFO"


class MetricsConfig(_BaseConfig):
    enabled: bool = False


class PeriodicGcConfig(_BaseConfig):
    interval: int = 300
    jitter: int = 60


class RuntimeProcessConfig(_BaseConfig):
    graceful_shutdown_timeout: float = 5.0


class TaskGeneratorConfig(_BaseConfig):
    type: TaskGeneratorType
    max_qps: int | None = None
    weight: int = 1
    input_file: str = DEFAULT_INPUT_FILE


class DispatcherConfig(RuntimeProcessConfig):
    max_in_flight: int = 16
    max_attempts: int = 3
    task_generators: list[TaskGeneratorConfig] = Field(
        default_factory=lambda: [
            TaskGeneratorConfig(
                type=TaskGeneratorType.LOCAL_JSONL,
                max_qps=1,
                weight=1,
            )
        ]
    )


class EngineConfig(RuntimeProcessConfig):
    pass


class ResultSinkConfig(_BaseConfig):
    output_file: str = DEFAULT_OUTPUT_FILE


class ModelConfig(_BaseConfig):
    model_name: str = DEFAULT_XAI_MODEL
    endpoint: str = DEFAULT_XAI_API_BASE
    timeout_seconds: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 1024


class EapiModelConfig(ModelConfig):
    pass


class TextEmbeddingConfig(_BaseConfig):
    model_name: str = os.getenv(
        "GROX_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
    )
    cache_dir: str | None = os.getenv("GROX_EMBEDDING_CACHE_DIR")


class GroxConfig(_BaseConfig):
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    periodic_gc: PeriodicGcConfig = Field(default_factory=PeriodicGcConfig)
    dispatcher: DispatcherConfig = Field(default_factory=DispatcherConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    result_sink: ResultSinkConfig = Field(default_factory=ResultSinkConfig)
    text_embedding: TextEmbeddingConfig = Field(default_factory=TextEmbeddingConfig)
    models: dict[ModelName, ModelConfig] = Field(default_factory=dict)
    eapi_models: dict[ModelName, EapiModelConfig] = Field(default_factory=dict)

    def get_model(self, name: ModelName) -> ModelConfig:
        return self.models.get(name, ModelConfig())

    def get_eapi_model(self, name: ModelName) -> EapiModelConfig:
        return self.eapi_models.get(name, EapiModelConfig())


grox_config = GroxConfig()
