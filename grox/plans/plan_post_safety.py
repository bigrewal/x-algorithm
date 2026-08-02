from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_filters import TaskPostSafetyDeluxeFilter
from grox.tasks.task_post_safety_screen_deluxe import TaskPostSafetyScreenDeluxe
from grox.tasks.task_rate_limit import TaskRateLimitPostSafetyAnnotationWithPost


class PlanPostSafety(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.POST_SAFETY
    TASKS = {
        "task_post_safety_filter": TaskPostSafetyDeluxeFilter,
        "task_post_safety_rate_limit": TaskRateLimitPostSafetyAnnotationWithPost,
        "task_post_safety_screen": TaskPostSafetyScreenDeluxe,
    }
    TASK_DEPENDENCIES = {
        "task_post_safety_filter": set(),
        "task_post_safety_rate_limit": {"task_post_safety_filter"},
        "task_post_safety_screen": {"task_post_safety_rate_limit"},
    }
