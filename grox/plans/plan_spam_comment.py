from grox.plans.plan import Plan
from grox.schedules.types import TaskEligibility
from grox.tasks.task_filters import TaskSpamFilter
from grox.tasks.task_rate_limit import TaskRateLimitReplySpamAnnotationWithPost
from grox.tasks.task_spam_detection import TaskSpamDetection


class PlanSpamComment(Plan):
    REQUIRED_ELIGIBILITY = TaskEligibility.SPAM_COMMENT
    TASKS = {
        "task_spam_filter": TaskSpamFilter,
        "task_spam_rate_limit": TaskRateLimitReplySpamAnnotationWithPost,
        "task_spam_detection": TaskSpamDetection,
    }
    TASK_DEPENDENCIES = {
        "task_spam_filter": set(),
        "task_spam_rate_limit": {"task_spam_filter"},
        "task_spam_detection": {"task_spam_rate_limit"},
    }
