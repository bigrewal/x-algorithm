from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_filters import TaskSafetyPtosFilter
from grox.tasks.task_rate_limit import TaskRateLimitSafetyPtosAnnotationWithPost
from grox.tasks.task_safety_ptos_category import TaskSafetyPtosCategoryDetection
from grox.tasks.task_safety_ptos_policy import TaskSafetyPtosPolicyDetection


class PlanSafetyPtos(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.SAFETY_PTOS
    TASKS = {
        "task_safety_filter": TaskSafetyPtosFilter,
        "task_safety_rate_limit": TaskRateLimitSafetyPtosAnnotationWithPost,
        "task_safety_category": TaskSafetyPtosCategoryDetection,
        "task_safety_policy": TaskSafetyPtosPolicyDetection,
    }
    TASK_DEPENDENCIES = {
        "task_safety_filter": set(),
        "task_safety_rate_limit": {"task_safety_filter"},
        "task_safety_category": {"task_safety_rate_limit"},
        "task_safety_policy": {"task_safety_category"},
    }
