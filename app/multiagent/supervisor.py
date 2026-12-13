"""The supervisor: the node that decides which specialist acts next.

Built by hand with `StateGraph` and `Command`, so that every routing decision
is our own code, shows up in the trace and is stored in the state. The model
proposes the next specialist; three deterministic brakes decide whether the
proposal stands:

* a step budget (`max_steps`): the hard ceiling on loops and spend;
* a legality guard: a specialist whose inputs do not exist yet, or that already
  acted in this run, is refused;
* a fallback: when the model fails or proposes something illegal, the
  dependency ladder picks the next specialist, so the run still finishes.

With `router="rules"` the ladder is followed without calling the model.
"""

from typing import Any

import logfire
import structlog
from langgraph.types import Command

from app.multiagent.deps import AgentDependencies
from app.multiagent.schemas import SupervisorDecision
from app.multiagent.state import MultiAgentState
from app.prompts.loader import render_multiagent_prompt

logger = structlog.get_logger(__name__)

# Each specialist needs what the previous one produces.
LADDER = ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator"]
FINISH = "finish"
REVIEW_GATE = "human_review_gate"
MAX_REASON_CHARS = 300


def _already_ran(agent: str, state: MultiAgentState) -> bool:
    """Whether the supervisor already dispatched `agent` in this run.

    Based on the routing history, not on the agent's output: a search that
    finds nothing leaves `budget_matches` empty, and an output-based check
    would send the run back to the searcher forever."""
    return any(row.get("next_agent") == agent for row in state.get("routing_history") or [])


def _inputs_ready(agent: str, state: MultiAgentState) -> bool:
    if agent == "requirements_extractor":
        return bool(state.get("transcript"))
    if agent == "budget_searcher":
        return bool(state.get("components"))
    if agent == "estimate_generator":
        # Needs a finished search, not a non-empty one: a project without
        # precedent must still get an estimate (flagged as ungrounded).
        return bool(state.get("components")) and _already_ran("budget_searcher", state)
    if agent == "coherence_validator":
        return bool(state.get("estimate"))
    return False


def is_legal(target: str, state: MultiAgentState) -> bool:
    if target == FINISH:
        # The gate downstream decides whether an under-cooked estimate may go through.
        return True
    return target in LADDER and _inputs_ready(target, state) and not _already_ran(target, state)


def fallback_next(state: MultiAgentState) -> str:
    """The first specialist on the ladder that can still act."""
    return next((agent for agent in LADDER if is_legal(agent, state)), FINISH)


def summarise(state: MultiAgentState) -> str:
    """The compact digest the router reads: what exists, not what it says."""
    components = state.get("components") or []
    matches = state.get("budget_matches") or []
    dispatched = [row.get("next_agent") for row in state.get("routing_history") or []]
    names = ", ".join(c["name"] for c in components[:6]) or "none"
    return "\n".join(
        [
            "Current state:",
            f"- transcript: {len(state.get('transcript') or '')} characters",
            f"- requirements: {len(state.get('requirements') or [])} extracted",
            f"- components: {len(components)} classified ({names})",
            f"- budget_matches: {len(matches)} references covering "
            f"{len({m['component'] for m in matches})} of {len(components)} components",
            f"- estimate: {'produced' if state.get('estimate') else 'not produced yet'}",
            f"- validation: {'done' if state.get('validation') else 'not done yet'}",
            f"- specialists already dispatched: {', '.join(dispatched) or 'none'}",
            "",
            "Which specialist acts next?",
        ]
    )


async def _ask_model(state: MultiAgentState, deps: AgentDependencies) -> SupervisorDecision:
    response = await deps.client.responses.parse(
        model=deps.router_model,
        instructions=render_multiagent_prompt("supervisor"),
        input=summarise(state),
        text_format=SupervisorDecision,
        reasoning={"effort": deps.router_effort},
    )
    if response.output_parsed is None:
        raise ValueError("The router returned no structured output.")
    return response.output_parsed


async def supervisor(state: MultiAgentState, deps: AgentDependencies) -> Command:
    """Route to the next specialist, or to the review gate when the work is done."""
    step = int(state.get("supervisor_steps") or 0)
    with logfire.span("supervisor: route") as span:
        if step >= deps.max_steps:
            target, source = FINISH, "limit"
            reason = f"step budget of {deps.max_steps} exhausted; finishing"
            logger.warning("supervisor_step_budget_exhausted", step=step)
        elif deps.router == "rules":
            target, source = fallback_next(state), "rules"
            reason = f"dependency ladder: {target} is the first specialist that can act"
        else:
            try:
                decision = await _ask_model(state, deps)
                target, reason, source = decision.next_agent, decision.reason.strip(), "llm"
            except Exception as exc:  # noqa: BLE001 - routing must survive a model failure
                target, source = fallback_next(state), "fallback"
                reason = f"router unavailable ({type(exc).__name__}); dependency ladder used"
                logger.error("supervisor_route_failed", step=step, error_type=type(exc).__name__)
            if not is_legal(target, state):
                proposed, target, source = target, fallback_next(state), "fallback"
                reason = f"router proposed {proposed!r}, which is not legal in this state; changed to {target!r}"
                logger.warning("supervisor_route_overridden", step=step, proposed=proposed, chosen=target)

        reason = reason[:MAX_REASON_CHARS]
        span.set_attribute("step", step)
        span.set_attribute("next_agent", target)
        span.set_attribute("source", source)
        span.set_attribute("reason", reason)

    logger.info("supervisor_route", step=step, next_agent=target, source=source, reason=reason)
    update: dict[str, Any] = {
        "next_agent": target,
        "route_reason": reason,
        "supervisor_steps": step + 1,
        "routing_history": [{"step": step, "next_agent": target, "reason": reason, "source": source}],
    }
    return Command(goto=REVIEW_GATE if target == FINISH else target, update=update)
