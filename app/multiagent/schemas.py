"""Pydantic models: the supervisor's structured output and the HTTP contract."""

from typing import Any, Literal

from pydantic import BaseModel, Field

AgentName = Literal["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator"]


# --- Structured output of the supervisor (strict mode: no Field constraints) ---
class SupervisorDecision(BaseModel):
    next_agent: Literal["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator", "finish"]
    reason: str


# --- HTTP contract ---------------------------------------------------------------
class AgentEstimateRequest(BaseModel):
    transcript: str = Field(min_length=50, max_length=60_000)


class ReviewDecision(BaseModel):
    """What the reviewer sends to resume a paused run."""

    decision: Literal["approve", "adjust", "reject"]
    # Only meaningful for "adjust": corrected hours by component name.
    component_hours: dict[str, float] = Field(default_factory=dict)
    note: str = Field(default="", max_length=1000)


class PendingReview(BaseModel):
    reasons: list[str]
    confidence: float | None
    threshold: float
    estimate: dict[str, Any] | None
    validation: dict[str, Any] | None


class AgentRunResponse(BaseModel):
    estimation_id: str
    # "paused" while a person has to decide, "completed" otherwise.
    state: Literal["paused", "completed"]
    # "awaiting_human_review" | "validated" | "needs_review" | "rejected"
    status: str
    pending_review: PendingReview | None
    estimate: dict[str, Any] | None
    confidence: float | None
    validation: dict[str, Any] | None
    requirements: list[str]
    components: list[dict[str, Any]]
    human_decision: dict[str, Any] | None
    routing_history: list[dict[str, Any]]
    agent_contributions: list[dict[str, Any]]
    privilege_violations: list[dict[str, Any]]
    errors: list[str]
