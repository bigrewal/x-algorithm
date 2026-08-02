import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from grox.config.config import TaskGeneratorType
from grox.data_loaders.data_types import Post
from grox.generators.task_generator import TaskGenerator
from grox.schedules.types import TaskEligibility, TaskPayload


logger = logging.getLogger(__name__)


class LocalInputRecord(BaseModel):
    """A single text-post task read from the local JSONL input."""

    model_config = ConfigDict(extra="forbid")

    payload_id: str | None = Field(default=None, min_length=1)
    post: Post
    eligibilities: set[TaskEligibility] = Field(min_length=1)
    deadline_secs: int = Field(default=300, gt=0)


class LocalJsonlTaskGenerator(TaskGenerator):
    """Validate and emit text-only tasks from a local JSONL file once."""

    TASK_GENERATOR_TYPE = TaskGeneratorType.LOCAL_JSONL

    def __init__(self, max_qps: int | None, input_file: str):
        super().__init__(max_qps)
        self._input_path = Path(input_file).expanduser()
        self._payloads: list[TaskPayload] = []

    def _load_payloads(self) -> list[TaskPayload]:
        path = self._input_path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Grox JSONL input file not found: {path}")

        records: list[tuple[int, LocalInputRecord]] = []
        with path.open(encoding="utf-8") as input_file:
            for line_number, raw_line in enumerate(input_file, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = LocalInputRecord.model_validate_json(line)
                except ValidationError as exc:
                    raise ValueError(
                        f"Invalid Grox JSONL record at {path}:{line_number}: {exc}"
                    ) from exc
                records.append((line_number, record))

        if not records:
            raise ValueError(f"Grox JSONL input file contains no records: {path}")

        now = int(time.time())
        payloads: list[TaskPayload] = []
        payload_lines: dict[str, int] = {}
        for line_number, record in records:
            payload_id = record.payload_id or f"local-{record.post.id}"
            if payload_id in payload_lines:
                first_line = payload_lines[payload_id]
                raise ValueError(
                    f"Duplicate payload_id {payload_id!r} at {path}:{line_number}; "
                    f"first used on line {first_line}"
                )
            payload_lines[payload_id] = line_number
            payloads.append(
                TaskPayload(
                    payload_id=payload_id,
                    post=record.post,
                    deadline_ts_secs=now + record.deadline_secs,
                    task_type=TaskGeneratorType.LOCAL_JSONL,
                    eligibilities=record.eligibilities,
                )
            )
        return payloads

    async def start(self) -> None:
        self._payloads = self._load_payloads()
        logger.info(
            "Loaded %d text task(s) from %s",
            len(self._payloads),
            self._input_path.resolve(),
        )

    async def _poll(self) -> AsyncGenerator[TaskPayload | None, None]:
        for payload in self._payloads:
            if self.is_shutdown():
                return
            logger.info("Emitting %s", payload.payload_id)
            yield payload
        while not self.is_shutdown():
            yield None
            await asyncio.sleep(0.25)
