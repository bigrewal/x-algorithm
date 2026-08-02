import logging
from abc import abstractmethod
from typing import Awaitable, override

from cachetools import TTLCache

from grox.data_loaders.data_types import Post
from grox.monitor.metrics import Metrics
from grox.schedules.types import TaskContext
from grox.tasks.task import Task, TaskStopExecution


logger = logging.getLogger(__name__)


class TaskRateLimit(Task):
    @classmethod
    async def _exec(cls, ctx: TaskContext) -> None:
        eligible = await cls._eligible(ctx)
        Metrics.counter("task.rate_limit.count").add(
            1, attributes={"task_name": cls.get_name(), "passed": eligible}
        )
        if not eligible:
            raise TaskStopExecution()

    @classmethod
    @abstractmethod
    def _eligible(cls, ctx: TaskContext) -> Awaitable[bool]:
        raise NotImplementedError()


class TaskRateLimitWithPost(TaskRateLimit):
    @override
    @classmethod
    async def _eligible(cls, ctx: TaskContext) -> bool:
        if not ctx.payload.post:
            return False
        return await cls._eligible_with_post(ctx.payload.post, ctx)

    @classmethod
    @abstractmethod
    def _eligible_with_post(cls, post: Post, ctx: TaskContext) -> Awaitable[bool]:
        raise NotImplementedError()


class _PerPostRateLimit(TaskRateLimitWithPost):
    CACHE: TTLCache = TTLCache(maxsize=10_000, ttl=60)

    @classmethod
    async def _eligible_with_post(cls, post: Post, ctx: TaskContext) -> bool:
        if post.id in cls.CACHE:
            logger.info("Post %s already hit %s", post.id, cls.get_name())
            return False
        cls.CACHE[post.id] = True
        return True


class TaskRateLimitBangerAnnotationWithPost(_PerPostRateLimit):
    CACHE = TTLCache(maxsize=10_000, ttl=60)


class TaskRateLimitReplySpamAnnotationWithPost(_PerPostRateLimit):
    CACHE = TTLCache(maxsize=10_000, ttl=60)


class TaskRateLimitReplyRankingAnnotationWithPost(_PerPostRateLimit):
    CACHE = TTLCache(maxsize=10_000, ttl=60)


class TaskRateLimitPostSafetyAnnotationWithPost(_PerPostRateLimit):
    CACHE = TTLCache(maxsize=10_000, ttl=60)


class TaskRateLimitSafetyPtosAnnotationWithPost(_PerPostRateLimit):
    CACHE = TTLCache(maxsize=10_000, ttl=60)
