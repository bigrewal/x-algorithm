import logging

from grox.classifiers.content.reply_ranking import ReplyScorer
from grox.data_loaders.data_types import Post
from grox.schedules.types import TaskContext
from grox.tasks.task import Task, TaskResultCategory, TaskWithPost


logger = logging.getLogger(__name__)


class TaskRankReplies(TaskWithPost):
    scorer = ReplyScorer()

    @classmethod
    async def exec(cls, ctx: TaskContext) -> TaskResultCategory:
        return await Task.exec.__wrapped__(cls, ctx)

    @classmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        logger.info("Ranking local text reply %s", post.id)
        ctx.reply_ranking_results.extend(await cls.scorer.score(post))
