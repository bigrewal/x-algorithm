import asyncio

from grox.plans.plan import Plan
from grox.plans.plan_initial_banger import PlanInitialBanger
from grox.plans.plan_post_safety import PlanPostSafety
from grox.plans.plan_reply_ranking import PlanReplyRanking
from grox.plans.plan_safety_ptos import PlanSafetyPtos
from grox.plans.plan_spam_comment import PlanSpamComment
from grox.plans.plan_text_embedding import PlanTextEmbedding
from grox.schedules.types import TaskPayload, TaskResult


class PlanMaster:
    ALL_PLANS: list[Plan] = [
        PlanInitialBanger(),
        PlanPostSafety(),
        PlanSpamComment(),
        PlanReplyRanking(),
        PlanSafetyPtos(),
        PlanTextEmbedding(),
    ]

    @classmethod
    async def exec(cls, task: TaskPayload) -> TaskResult:
        results = [
            result
            for result in await asyncio.gather(
                *(plan.execute(task) for plan in cls.ALL_PLANS)
            )
            if result is not None
        ]
        if not results:
            raise ValueError(f"Task {task.payload_id} has no supported eligibility")
        return cls.merge_results(task, results)

    @classmethod
    def merge_results(cls, task: TaskPayload, results: list[TaskResult]) -> TaskResult:
        embedding = next(
            (result.text_embedding for result in results if result.text_embedding),
            None,
        )
        safety = next(
            (
                result.safety_annotations
                for result in results
                if result.safety_annotations is not None
            ),
            None,
        )
        return TaskResult(
            task=task,
            content_categories=[
                category.model_copy()
                for result in results
                for category in result.content_categories
            ],
            reply_ranking_results=[
                score.model_copy()
                for result in results
                for score in result.reply_ranking_results
            ],
            safety_annotations=safety.model_copy(deep=True) if safety else None,
            text_embedding=embedding,
            task_started_at=min(result.task_started_at for result in results),
            task_finished_at=max(result.task_finished_at for result in results),
            reason="\n".join(result.reason for result in results if result.reason),
            success=all(result.success for result in results),
            error="\n".join(
                result.error or "unknown error"
                for result in results
                if not result.success
            ),
        )
