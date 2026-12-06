"""Pydantic models: structured outputs of the LLM steps and the HTTP contract."""

from typing import Any, Literal

from pydantic import BaseModel, Field

ComponentCategory = Literal[
    "backend",
    "frontend",
    "mobile",
    "integration",
    "data_analytics",
    "infrastructure",
    "other",
]


# --- Structured outputs (strict mode: no Field constraints) -------------------
class RequirementsOutput(BaseModel):
    requirements: list[str]


class ClassifiedComponent(BaseModel):
    name: str
    category: ComponentCategory
    search_query: str


class ComponentsOutput(BaseModel):
    components: list[ClassifiedComponent]


class ReferenceSelection(BaseModel):
    component: str
    # 1-based positions in the candidate list shown for that component.
    selected_positions: list[int]
    rationale: str


class SelectionOutput(BaseModel):
    selections: list[ReferenceSelection]
    assumptions: list[str]


# --- HTTP contract ------------------------------------------------------------
class GraphEstimateRequest(BaseModel):
    transcript: str = Field(min_length=50, max_length=60_000)


class GraphEstimateResponse(BaseModel):
    estimation_id: str
    status: Literal["validated", "needs_review"]
    estimate: dict[str, Any]
    validation: dict[str, Any]
    requirements: list[str]
    components: list[dict[str, Any]]
    errors: list[str]


class GraphStateResponse(BaseModel):
    """Checkpointed state of a past execution, read back from Postgres."""

    estimation_id: str
    next_nodes: list[str]
    values: dict[str, Any]
