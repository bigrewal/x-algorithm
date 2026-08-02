import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from grox.schedules.types import TaskResult


logger = logging.getLogger(__name__)


class LocalJsonlResultSink:
    """Append terminal Grox task results to a local JSONL file."""

    def __init__(self, output_file: str):
        self.output_path = Path(output_file).expanduser()

    def _prepare(self) -> None:
        path = self.output_path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)

    async def start(self) -> None:
        await asyncio.to_thread(self._prepare)
        logger.info("Writing terminal task results to %s", self.output_path.resolve())

    @staticmethod
    def _serialize(result: TaskResult) -> str:
        record = {
            "written_at": datetime.now(UTC).isoformat(),
            **result.model_dump(mode="json"),
        }
        return json.dumps(record, ensure_ascii=False, separators=(",", ":"))

    def _append(self, line: str) -> None:
        with self.output_path.resolve().open("a", encoding="utf-8") as output_file:
            output_file.write(line)
            output_file.write("\n")

    async def write(self, result: TaskResult) -> None:
        await asyncio.to_thread(self._append, self._serialize(result))
        logger.debug("Persisted terminal result for %s", result.task.payload_id)
