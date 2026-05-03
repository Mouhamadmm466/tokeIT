from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator


class SessionStatus(str, Enum):
    ACTIVE = "active"
    STOPPED = "stopped"
    ABORTED = "aborted"


class CompletionLevel(str, Enum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    BLOCKED = "blocked"


class Session(BaseModel):
    model_config = ConfigDict()

    id: str = Field(default_factory=lambda: uuid4().hex)
    label: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    model: str = "claude-sonnet-4"
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    stopped_at: Optional[datetime] = None

    # Token usage
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache_read_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None

    # Cost
    cost_usd: Optional[float] = None
    cost_overridden: bool = False

    # Status
    status: SessionStatus = SessionStatus.ACTIVE
    completion: CompletionLevel = CompletionLevel.PARTIAL
    efficiency_score: Optional[float] = None
    notes: Optional[str] = None

    # Provider tracking
    provider: str = "claude_code"
    provider_session_id: Optional[str] = None

    # Git outcome — auto-detected or manually entered
    git_lines_added: Optional[int] = None
    git_lines_removed: Optional[int] = None
    git_files_changed: Optional[int] = None
    git_commits: Optional[int] = None
    git_branch: Optional[str] = None
    output_description: Optional[str] = None

    # Prompt profile — from transcript analysis
    prompt_retry_count: Optional[int] = None
    prompt_avg_input_per_msg: Optional[float] = None
    cache_hit_rate: Optional[float] = None
    conversation_depth: Optional[int] = None

    @field_validator("started_at", "stopped_at", mode="before")
    @classmethod
    def parse_datetime(cls, v: object) -> Optional[datetime]:
        if v is None:
            return None
        if isinstance(v, datetime):
            return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
        if isinstance(v, str):
            dt = datetime.fromisoformat(v)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        raise ValueError(f"Cannot parse datetime: {v!r}")

    @field_serializer("started_at", "stopped_at")
    def serialize_dt(self, v: Optional[datetime]) -> Optional[str]:
        return v.isoformat() if v is not None else None

    @model_validator(mode="after")
    def _soft_guards(self) -> "Session":
        return self

    @property
    def short_id(self) -> str:
        return self.id[:8]

    @property
    def duration_seconds(self) -> Optional[float]:
        if self.stopped_at is None:
            return None
        return (self.stopped_at - self.started_at).total_seconds()

    @property
    def total_tokens(self) -> Optional[int]:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens

    @property
    def has_token_data(self) -> bool:
        return self.total_tokens is not None

    @property
    def has_git_outcome(self) -> bool:
        return self.git_commits is not None or self.git_files_changed is not None

    @property
    def cost_per_commit(self) -> Optional[float]:
        if self.cost_usd and self.git_commits and self.git_commits > 0:
            return round(self.cost_usd / self.git_commits, 4)
        return None

    @property
    def cost_per_line(self) -> Optional[float]:
        if self.cost_usd and self.git_lines_added and self.git_lines_added > 0:
            return round(self.cost_usd / self.git_lines_added, 6)
        return None

    @property
    def tokens_per_line(self) -> Optional[float]:
        if self.total_tokens and self.git_lines_added and self.git_lines_added > 0:
            return round(self.total_tokens / self.git_lines_added, 1)
        return None


class PricingEntry(BaseModel):
    model: str
    aliases: list[str] = Field(default_factory=list)
    input_per_1m: float
    output_per_1m: float
    cache_read_per_1m: float = 0.0
    cache_write_per_1m: float = 0.0
    context_window_k: Optional[int] = None


class Config(BaseModel):
    version: int = 1
    default_model: str = "claude-sonnet-4"
    currency: str = "USD"
    pricing_overrides: dict[str, PricingEntry] = Field(default_factory=dict)

    score_weight_token_efficiency: float = 0.30
    score_weight_time_efficiency: float = 0.25
    score_weight_completion: float = 0.20
    score_weight_outcome: float = 0.25

    insight_high_cost_usd: float = 1.00
    insight_long_session_minutes: float = 120.0
    insight_high_token_ratio: float = 3.0

    git_auto_detect: bool = True


class PatternRecord(BaseModel):
    """A behavioral pattern detected across multiple sessions."""
    pattern_id: str
    first_seen: datetime
    last_seen: datetime
    occurrence_count: int = 1
    dismissed: bool = False
    data: dict[str, Any] = Field(default_factory=dict)

    @field_serializer("first_seen", "last_seen")
    def serialize_dt(self, v: datetime) -> str:
        return v.isoformat()

    @field_validator("first_seen", "last_seen", mode="before")
    @classmethod
    def parse_dt(cls, v: object) -> datetime:
        if isinstance(v, datetime):
            return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
        if isinstance(v, str):
            dt = datetime.fromisoformat(v)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        raise ValueError(f"Cannot parse datetime: {v!r}")


class Goal(BaseModel):
    """A user-defined performance target."""
    id: str = Field(default_factory=lambda: uuid4().hex[:8])
    metric: str
    target: float
    period: str = "weekly"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    active: bool = True

    @field_serializer("created_at")
    def serialize_dt(self, v: datetime) -> str:
        return v.isoformat()

    @field_validator("created_at", mode="before")
    @classmethod
    def parse_dt(cls, v: object) -> datetime:
        if isinstance(v, datetime):
            return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
        if isinstance(v, str):
            dt = datetime.fromisoformat(v)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        raise ValueError(f"Cannot parse datetime: {v!r}")

    @property
    def short_id(self) -> str:
        return self.id[:6]


VALID_GOAL_METRICS = {
    "cost_per_session",
    "cost_per_commit",
    "efficiency_score",
    "tokens_per_session",
    "cache_hit_rate",
}


class StorageEnvelope(BaseModel):
    schema_version: int = 1
    sessions: list[Session] = Field(default_factory=list)


class PatternsEnvelope(BaseModel):
    patterns: list[PatternRecord] = Field(default_factory=list)


class GoalsEnvelope(BaseModel):
    goals: list[Goal] = Field(default_factory=list)
