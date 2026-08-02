import logging

from grox.data_loaders.data_types import Post
from grox.embedder.text_embedder import LocalTextEmbedder
from grox.monitor.metrics import Metrics
from grox.schedules.types import TaskContext
from grox.tasks.task import TaskWithPost


logger = logging.getLogger(__name__)


class TaskTextEmbedding(TaskWithPost):
    @classmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        ctx.text_embedding = await LocalTextEmbedder.embed(post.text)
        Metrics.counter("task.text_embedding.success.count").add(1)
        logger.info(
            "Created %s-dimensional text embedding for post %s",
            len(ctx.text_embedding),
            post.id,
        )
