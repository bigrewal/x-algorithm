import logging
import traceback
from abc import ABC, abstractmethod
from enum import StrEnum
from functools import cache

from tenacity import retry, stop_after_attempt, wait_fixed

from grox.data_loaders.data_types import Post
from grox.lib.utils import camel_to_snake
from grox.monitor.metrics import Metrics
from grox.schedules.types import TaskContext


logger = logging.getLogger(__name__)


class TaskResultCategory(StrEnum):
    SUCCESS = "success"
    SKIPPED = "skipped"


class TaskStopExecution(Exception):
    pass


class Task(ABC):
    @classmethod
    @retry(stop=stop_after_attempt(2), wait=wait_fixed(1))
    async def exec(cls, ctx: TaskContext) -> TaskResultCategory:
        attributes = {"task_name": cls.get_name()}
        Metrics.counter("task.exec.count").add(1, attributes=attributes)
        if cls._should_skip(ctx):
            return TaskResultCategory.SKIPPED
        try:
            await cls._exec(ctx)
        except TaskStopExecution:
            logger.info("[%s] skipping task", cls.get_name())
            return TaskResultCategory.SKIPPED
        except Exception:
            logger.error(
                "[%s] failed:\n%s", cls.get_name(), traceback.format_exc()
            )
            raise
        return TaskResultCategory.SUCCESS

    @classmethod
    @abstractmethod
    async def _exec(cls, ctx: TaskContext) -> None:
        raise NotImplementedError()

    @classmethod
    def _should_skip(cls, ctx: TaskContext) -> bool:
        return False

    @classmethod
    @cache
    def get_name(cls) -> str:
        return camel_to_snake(cls.__name__)


class TaskWithPost(Task):
    @classmethod
    async def _exec(cls, ctx: TaskContext) -> None:
        post = ctx.payload.post
        if not post:
            raise TaskStopExecution("No post for task")
        await cls._exec_with_post(ctx, post)

    @classmethod
    @abstractmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        raise NotImplementedError()
