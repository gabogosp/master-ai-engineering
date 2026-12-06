"""Human review gate: the run pauses when the estimate is not reliable enough.

The validator writes facts (confidence, whether something is out of range, how
many components have precedent) and this module decides what they mean, so the
thresholds can change without touching the validator.

The pause is triggered by any of:

1. confidence below the configured threshold;
2. an estimate outside the range its historical references imply;
3. components without any historical reference: they are costed at zero, so
   the total has a known hole (the transcript has no precedent for them).

`interrupt()` stores the pending question in the checkpoint and stops the run.
On resume LangGraph runs this node again from its first line and `interrupt()`
returns the human's answer; for that reason the decision to pause is a pure
function of the state, and `interrupt()` is called before anything is written.
"""

from typing import Any

import logfire
import structlog
from langgraph.types import interrupt

from app.graph.nodes import _normalize
from app.multiagent.deps import AgentDependencies
from app.multiagent.privilege import record_human_action
from app.multiagent.state import MultiAgentState

logger = structlog.get_logger(__name__)


def review_reasons(state: MultiAgentState, *, confidence_threshold: float, max_unbudgeted: int) -> list[str]:
    """The trigger conditions that hold. An empty list means the run may finish."""
    reasons: list[str] = []
    confidence = state.get("confidence")
    if confidence is not None and confidence < confidence_threshold:
        reasons.append(f"confidence {confidence:.2f} is below the {confidence_threshold:.2f} threshold")
    if state.get("out_of_range"):
        reasons.append("the estimate falls outside the range implied by its historical references")
    unbudgeted = (state.get("estimate") or {}).get("unbudgeted_components") or []
    if len(unbudgeted) > max_unbudgeted:
        reasons.append(
            f"{len(unbudgeted)} component(s) have no precedent in the historical budgets and are costed at 0 h: "
            + ", ".join(unbudgeted)
        )
    if not state.get("components"):
        reasons.append("no component could be identified in the transcript")
    return reasons


def apply_decision(state: MultiAgentState, decision: dict[str, Any]) -> tuple[dict[str, Any], str, list[str]]:
    """Fold the reviewer's answer into the estimate. Returns `(estimate, status, errors)`."""
    estimate = dict(state.get("estimate") or {})
    action = decision.get("decision", "approve")
    if action == "reject":
        # Kept as it was: a rejected estimate is evidence of what was reviewed.
        return estimate, "rejected", []

    errors: list[str] = []
    if action == "adjust":
        overrides = {_normalize(name): hours for name, hours in (decision.get("component_hours") or {}).items()}
        components = []
        for component in estimate.get("components", []):
            key = _normalize(component["name"])
            if key in overrides:
                component = {**component, "hours": round(float(overrides.pop(key)), 1), "adjusted_by_human": True}
            components.append(component)
        errors += [f"The adjustment named an unknown component: '{name}'." for name in overrides]
        estimate["components"] = components
        estimate["total_hours"] = round(sum(c["hours"] for c in components), 1)
    # The decision is the reviewer's, but it must leave a trace when it accepts a hole in the total.
    left_at_zero = [c["name"] for c in estimate.get("components", []) if c["hours"] <= 0 and not c.get("has_references")]
    if left_at_zero:
        errors.append(f"{len(left_at_zero)} component(s) remain costed at 0 h after the review: {', '.join(left_at_zero)}.")
    return estimate, "validated", errors


async def human_review_gate(state: MultiAgentState, deps: AgentDependencies) -> dict[str, Any]:
    reasons = review_reasons(
        state, confidence_threshold=deps.confidence_threshold, max_unbudgeted=deps.max_unbudgeted
    )

    if not reasons:
        with logfire.span("gate: human_review") as span:
            span.set_attribute("paused", False)
            valid = (state.get("validation") or {}).get("valid", False)
            return {
                "needs_human_review": False,
                "review_reasons": [],
                "status": "validated" if valid else "needs_review",
            }

    # Called first and outside any span: on resume this node runs again from here.
    answer = interrupt(
        {
            "reasons": reasons,
            "confidence": state.get("confidence"),
            "threshold": deps.confidence_threshold,
            "estimate": state.get("estimate"),
            "validation": state.get("validation"),
        }
    )

    with logfire.span("gate: human_review") as span:
        decision = answer or {}
        estimate, status, errors = apply_decision(state, decision)
        action = decision.get("decision", "approve")
        span.set_attribute("paused", True)
        span.set_attribute("decision", action)
        logger.info("human_review_resumed", estimation_id=state.get("estimation_id"), decision=action, status=status)
        step = max(int(state.get("supervisor_steps") or 0) - 1, 0)
        note = decision.get("note") or "no note"
        return {
            "estimate": estimate,
            "status": status,
            "human_decision": decision,
            "needs_human_review": True,
            "review_reasons": reasons,
            "errors": errors,
            "agent_contributions": [
                record_human_action(
                    step=step, summary=f"human {action}: {note}", estimation_id=state.get("estimation_id")
                )
            ],
        }
