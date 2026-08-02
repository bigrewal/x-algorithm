from grox.classifiers.content.banger_initial_screen import BangerInitialScreenClassifier
from grox.data_loaders.data_types import ContentCategoryType, Post
from grox.monitor.metrics import Metrics
from grox.schedules.types import TaskContext
from grox.tasks.task import Task, TaskResultCategory, TaskWithPost


class TaskBangerScreen(TaskWithPost):
    classifier = BangerInitialScreenClassifier()

    @classmethod
    async def exec(cls, ctx: TaskContext) -> TaskResultCategory:
        return await Task.exec.__wrapped__(cls, ctx)

    @classmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        results = await cls.classifier.classify(post, topics=None)
        ctx.content_categories.extend(results)
        if any(
            result.positive
            for result in results
            if result.category == ContentCategoryType.BANGER_INITIAL_SCREEN
        ):
            Metrics.counter("task.banger_initial_screen.passed.count").add(1)
