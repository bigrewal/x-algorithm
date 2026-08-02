from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class _BaseModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ContentCategoryType(StrEnum):
    SPAM_COMMENT = "spam_comment"
    BANGER_INITIAL_SCREEN = "banger_initial_screen"
    GROK_RANKER = "grok_ranker"
    POST_SAFETY_SCREEN = "post_safety_screen"
    SAFETY_PTOS = "safety_ptos"


class SafetyPolicyCategory(StrEnum):
    ViolentMedia = "ViolentMedia"
    AdultContent = "AdultContent"
    Spam = "Spam"
    IllegalAndRegulatedBehaviors = "IllegalAndRegulatedBehaviors"
    HateOrAbuse = "HateOrAbuse"
    ViolentSpeech = "ViolentSpeech"
    SuicideOrSelfHarm = "SuicideOrSelfHarm"


class SafetyPolicyType(StrEnum):
    NoViolation = "NoViolation"
    AdultContentSexualHard = "AdultContentSexualHard"
    AdultContentSexualSoft = "AdultContentSexualSoft"


class TweetBoolMetadata(_BaseModel):
    isHighQuality: bool = False
    isNsfw: bool = False
    isGore: bool = False
    isViolent: bool = False
    isSpam: bool = False
    isSoftNsfw: bool = False
    isAdult: bool = False


class ContentCategoryScore(_BaseModel):
    id: int | str
    name: str
    score: float
    category_id: int | str | None = None


class ContentCategoryResult(_BaseModel):
    category: ContentCategoryType
    positive: bool
    score: float
    reason: str = ""
    summary: str = ""
    tags: list[str] = Field(default_factory=list)
    taxonomy_categories: list[ContentCategoryScore] = Field(default_factory=list)
    tweet_bool_metadata: TweetBoolMetadata | None = None
    is_image_editable_by_grok: bool | None = None
    slop_score: int | None = None
    has_minor_score: float | None = None


class ReplyScoreResult(_BaseModel):
    score: float
    reason: str = ""


class SpamSampleResult(_BaseModel):
    decision: str
    reason: str = ""


class SafetyPolicy(_BaseModel):
    policyType: SafetyPolicyType = SafetyPolicyType.NoViolation
    confidenceScore: float | None = None
    reason: str = ""


class SafetyPtosViolatedPolicy(_BaseModel):
    category: SafetyPolicyCategory
    score: float | None = None
    reason: str = ""
    safetyPolicy: SafetyPolicy | None = None


class SafetyPostAnnotations(_BaseModel):
    violatedPolicies: list[SafetyPtosViolatedPolicy] = Field(default_factory=list)


class User(_BaseModel):
    id: int = 0
    handle: str | None = None
    name: str | None = None
    follower_count: int | None = None
    following_count: int | None = None
    is_verified: bool = False
    is_protected: bool = False


class Post(_BaseModel):
    id: str
    text: str = ""
    user: User | None = None
    ancestors: list[Post] = Field(default_factory=list)
    quoted_post: Post | None = None
    summary: str = ""
    created_at: datetime | None = None


class UserContext(_BaseModel):
    user: User
    recent_posts: list[Post] = Field(default_factory=list)


Post.model_rebuild()
UserContext.model_rebuild()
