from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_text_embedding import TaskTextEmbedding


class PlanTextEmbedding(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.TEXT_EMBEDDING

    TASKS = {"task_text_embedding": TaskTextEmbedding}
    TASK_DEPENDENCIES = {"task_text_embedding": set()}
