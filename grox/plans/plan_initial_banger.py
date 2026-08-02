from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_banger_screen import TaskBangerScreen
from grox.tasks.task_filters import TaskInitialBangerFilter
from grox.tasks.task_rate_limit import TaskRateLimitBangerAnnotationWithPost


class PlanInitialBanger(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.BANGER_INITIAL_SCREEN
    TASKS = {
        "task_initial_banger_filter": TaskInitialBangerFilter,
        "task_banger_rate_limit": TaskRateLimitBangerAnnotationWithPost,
        "task_banger_screen": TaskBangerScreen,
    }
    TASK_DEPENDENCIES = {
        "task_initial_banger_filter": set(),
        "task_banger_rate_limit": {"task_initial_banger_filter"},
        "task_banger_screen": {"task_banger_rate_limit"},
    }
