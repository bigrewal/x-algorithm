import time
from enum import StrEnum

from pydantic import BaseModel, Field

from grox.config.config import TaskGeneratorType
from grox.data_loaders.data_types import (
    ContentCategoryResult,
    Post,
    ReplyScoreResult,
    SafetyPostAnnotations,
    User,
    UserContext,
)


class TaskEligibility(StrEnum):
    SPAM_COMMENT = "spam_comment"
    BANGER_INITIAL_SCREEN = "banger_initial_screen"
    REPLY_RANKING = "reply_ranking"
    SAFETY_PTOS = "safety_ptos"
    POST_SAFETY = "post_safety"
    TEXT_EMBEDDING = "text_embedding"


class TaskPayload(BaseModel):
    payload_id: str
    post: Post | None = None
    user: User | None = None
    user_context: UserContext | None = None
    attempt: int = 0
    eligibilities: set[TaskEligibility] = Field(default_factory=set)
    deadline_ts_secs: int | None = None
    task_type: TaskGeneratorType | None = None


class TaskResult(BaseModel):
    task: TaskPayload
    task_started_at: float
    task_finished_at: float = Field(default_factory=time.perf_counter)
    content_categories: list[ContentCategoryResult] = Field(default_factory=list)
    reply_ranking_results: list[ReplyScoreResult] = Field(default_factory=list)
    safety_annotations: SafetyPostAnnotations | None = None
    text_embedding: list[float] | None = None
    reason: str = ""
    success: bool = True
    error: str | None = None


class TaskContext:
    def __init__(self, task: TaskPayload):
        self.payload = task
        self.eligibilities = task.eligibilities.copy()
        self.content_categories: list[ContentCategoryResult] = []
        self.reply_ranking_results: list[ReplyScoreResult] = []
        self.safety_annotations: SafetyPostAnnotations | None = None
        self.text_embedding: list[float] | None = None
        self.reason = ""
        self.start_time = time.perf_counter()
        self.errors: list[Exception] = []


class TaskError(Exception):
    pass
