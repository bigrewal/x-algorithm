from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class _NoopInstrument:
    name: str

    def add(self, value: float, attributes: dict[str, Any] | None = None) -> None:
        return None

    def set(self, value: float, attributes: dict[str, Any] | None = None) -> None:
        return None

    def record(self, value: float, attributes: dict[str, Any] | None = None) -> None:
        return None


@dataclass(frozen=True)
class _NoopTracer:
    name: str

    def start_as_current_span(self, name: str):
        return nullcontext()


class Metrics:
    """Small replacement for the missing internal monitor.metrics module."""

    _proc_name: str | None = None
    _config: Any = None

    @classmethod
    def init(cls, proc_name: str, config: Any = None) -> None:
        cls._proc_name = proc_name
        cls._config = config

    @staticmethod
    def counter(name: str, **kwargs: Any) -> _NoopInstrument:
        return _NoopInstrument(name)

    @staticmethod
    def gauge(name: str, **kwargs: Any) -> _NoopInstrument:
        return _NoopInstrument(name)

    @staticmethod
    def histogram(name: str, **kwargs: Any) -> _NoopInstrument:
        return _NoopInstrument(name)

    @staticmethod
    def tracer(name: str, **kwargs: Any) -> _NoopTracer:
        return _NoopTracer(name)
