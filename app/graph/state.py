"""Shared, typed state of the estimation graph.

Every node receives the whole state and returns a partial update. Fields
declared with a reducer (`Annotated[..., operator.add]`) are accumulators:
the update of a node is appended to what is already there instead of
replacing it. Plain fields are overwritten.
"""

import operator
from typing import Annotated, Any, TypedDict


class Component(TypedDict):
    name: str
    category: str
    # Short English description used as the retrieval query (the budget
    # corpus is in English, the transcripts need not be).
    search_query: str


class BudgetMatch(TypedDict):
    component: str
    reference_budget_id: str
    # Hours recorded in the historical budget.
    hours: float
    # Position of the match among the component's candidates (1 = best).
    rank: int
    summary: str


class EstimationState(TypedDict, total=False):
    transcript: str
    requirements: list[str]
    components: list[Component]
    # Accumulator: grows as each component is searched.
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: dict[str, Any] | None
    validation: dict[str, Any] | None
    # "validated" | "needs_review"
    status: str | None
    # Accumulator: non-fatal problems noticed along the way.
    errors: Annotated[list[str], operator.add]
