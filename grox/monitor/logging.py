from __future__ import annotations

import contextvars
import logging
from typing import Any


_context: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "grox_logging_context", default={}
)


class Logging:
    """Small replacement for the missing internal monitor.logging module.

    The original service likely pushed structured context into a centralized
    logging stack. Locally we keep the API shape and configure standard Python
    logging so the rest of Grox can run without that internal dependency.
    """

    @staticmethod
    def config(config: Any = None) -> None:
        level_name = getattr(config, "level", None) or getattr(config, "log_level", None)
        level = getattr(logging, str(level_name or "INFO").upper(), logging.INFO)

        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )

    @staticmethod
    def set_context(**kwargs: Any) -> None:
        current = dict(_context.get())
        current.update({key: value for key, value in kwargs.items() if value is not None})
        _context.set(current)

    @staticmethod
    def get_context() -> dict[str, Any]:
        return dict(_context.get())

    @staticmethod
    def clear_context() -> None:
        _context.set({})
