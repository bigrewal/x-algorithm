from grox.classifiers.content.safety_ptos import SafetyPtosPolicyClassifier
from grox.data_loaders.data_types import Post
from grox.schedules.types import TaskContext
from grox.tasks.task import Task, TaskResultCategory, TaskWithPost


class TaskSafetyPtosPolicyDetection(TaskWithPost):
    classifier = SafetyPtosPolicyClassifier()

    @classmethod
    async def _exec_with_post(cls, ctx: TaskContext, post: Post) -> None:
        if not ctx.safety_annotations:
            return
        for violation in ctx.safety_annotations.violatedPolicies:
            violation.safetyPolicy = await cls.classifier.classify_policy_for_violation(
                post, violation
            )

    @classmethod
    async def exec(cls, ctx: TaskContext) -> TaskResultCategory:
        return await Task.exec.__wrapped__(cls, ctx)
