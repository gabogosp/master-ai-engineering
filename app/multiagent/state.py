"""Shared state of the multi-agent estimation flow.

`MultiAgentState` extends the state of the estimation graph, so the
accumulators already defined there (`budget_matches`, `errors`) keep working
and the agents read and write the same fields.

Two accumulators are new:

* `routing_history`: one row per supervisor decision, with the reason given.
* `agent_contributions`: the audit trail, one row per action of an agent
  (model call, tool call, denied tool call, human decision).

Both use keyed reducers instead of plain concatenation. When a run is resumed
after a human pause, LangGraph executes the interrupted node again from its
first line; a keyed reducer replaces a repeated row instead of duplicating it.
"""

from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from app.graph.state import EstimationState


class AgentContribution(TypedDict, total=False):
    step: int
    agent: str
    action: str
    tool: str | None
    # "ok" | "denied" | "error"
    outcome: str
    summary: str
    # Short fingerprint of the tool arguments (same call, same digest).
    args_digest: str | None
    duration_ms: int | None


class RoutingRecord(TypedDict, total=False):
    step: int
    next_agent: str
    reason: str
    # Who actually decided: "llm" (the model's choice stood), "rules" (rule
    # based router), "fallback" (the model's choice was overridden or the model
    # failed) or "limit" (step budget exhausted).
    source: str


def _keyed_append(
    existing: list[dict] | None, new: list[dict] | None, *, key: Callable[[dict], tuple]
) -> list[dict]:
    """Append-only accumulator that is idempotent when a node runs twice.

    Rows keep the order in which they first appeared; a row whose key is already
    present replaces the previous one in place."""
    merged: dict[tuple, dict] = {}
    for item in [*(existing or []), *(new or [])]:
        merged[key(item)] = {**merged.get(key(item), {}), **item}
    return list(merged.values())


def _contribution_key(row: dict) -> tuple:
    # The digest is part of the key: one agent calls the same tool several
    # times in a single step (one search per component) with different arguments.
    return (row.get("step"), row.get("agent"), row.get("action"), row.get("args_digest"))


def append_contributions(existing: list[dict] | None, new: list[dict] | None) -> list[dict]:
    return _keyed_append(existing, new, key=_contribution_key)


def append_routing(existing: list[dict] | None, new: list[dict] | None) -> list[dict]:
    return _keyed_append(existing, new, key=lambda row: (row.get("step"),))


class MultiAgentState(EstimationState, total=False):
    estimation_id: str

    # --- supervisor ---
    next_agent: str | None
    route_reason: str | None
    # Written only by the supervisor, so it needs no reducer.
    supervisor_steps: int
    routing_history: Annotated[list[RoutingRecord], append_routing]
    agent_contributions: Annotated[list[AgentContribution], append_contributions]

    # --- facts written by the validator; the gate decides what they mean ---
    confidence: float | None
    out_of_range: bool | None
    grounded_components: int | None

    # --- human review gate ---
    needs_human_review: bool | None
    review_reasons: list[str]
    human_decision: dict[str, Any] | None


def privilege_violations(values: dict[str, Any]) -> list[dict]:
    """Every denied action recorded in the audit trail."""
    return [row for row in values.get("agent_contributions") or [] if row.get("outcome") == "denied"]
