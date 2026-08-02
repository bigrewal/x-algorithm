import logging

from grox.classifiers.content.safety_ptos import SafetyPtosCategoryClassifier
from grox.config.config import ModelName
from grox.data_loaders.data_types import Post
from grox.monitor.metrics import Metrics
from grox.schedules.types import TaskContext
from grox.tasks.task import Task, TaskResultCategory, TaskWithPost


logger = logging.getLogger(__name__)


class TaskSafetyPtosCategoryDetection(TaskWithPost):
    classifier = SafetyPtosCategoryClassifier(ModelName.VLM_SAFETY)

    @classmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        ctx.safety_annotations = await cls.classifier.classify_post(post)
        violations = ctx.safety_annotations.violatedPolicies
        Metrics.counter("task.safety_ptos_category.classified.count").add(1)
        logger.info("Post %s has %s safety violations", post.id, len(violations))

    @classmethod
    async def exec(cls, ctx: TaskContext) -> TaskResultCategory:
        return await Task.exec.__wrapped__(cls, ctx)
