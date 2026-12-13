"""Minimum privilege over tools, and the audit trail.

Each agent declares which tools it may call. Every tool call goes through
`guarded_call`, which checks the declaration before executing and records the
attempt (allowed or denied) as a structured log event and as a row in the
state's audit trail. The rows are returned, not written anywhere, so the agents
remain functions from state to a partial update.

Every action emits an `agent_action` event with the same set of keys, so a run
can be reconstructed from the log filtering by `estimation_id`. Denied calls
additionally emit `agent_privilege_denied` at error level.
"""

import hashlib
from collections.abc import Awaitable, Callable
from time import perf_counter
from typing import Any

import structlog
from pydantic import BaseModel

from app.multiagent.state import AgentContribution

logger = structlog.get_logger(__name__)

SEARCH_BUDGETS = "search_budgets"
CALCULATE_ESTIMATE = "calculate_estimate"
VALIDATE_ESTIMATE = "validate_estimate"

AGENT_PRIVILEGES: dict[str, frozenset[str]] = {
    # Routes only: holding no tool is what keeps it a router.
    "supervisor": frozenset(),
    # Pure reasoning over the transcript.
    "requirements_extractor": frozenset(),
    "budget_searcher": frozenset({SEARCH_BUDGETS}),
    "estimate_generator": frozenset({CALCULATE_ESTIMATE}),
    "coherence_validator": frozenset({VALIDATE_ESTIMATE}),
}

ToolHandler = Callable[[Any], Awaitable[dict[str, Any]]]
ToolRegistry = dict[str, ToolHandler]


class PrivilegeViolation(RuntimeError):
    """An agent tried to call a tool outside its declared set."""

    def __init__(self, agent: str, tool: str, allowed: frozenset[str]) -> None:
        self.agent, self.tool, self.allowed = agent, tool, allowed
        super().__init__(f"agent {agent!r} tried tool {tool!r}; its declared tools are {sorted(allowed) or 'none'}")


def allowed_tools(agent: str) -> frozenset[str]:
    """An agent that is not declared has no privilege at all."""
    return AGENT_PRIVILEGES.get(agent, frozenset())


def _digest(args: BaseModel) -> str:
    return hashlib.sha256(args.model_dump_json().encode("utf-8")).hexdigest()[:12]


def _elapsed_ms(started: float) -> int:
    return int((perf_counter() - started) * 1000)


def record_model_action(
    agent: str, action: str, *, step: int, summary: str, estimation_id: str | None, duration_ms: int | None = None
) -> AgentContribution:
    """Audit an action that used the model but no tool."""
    logger.info(
        "agent_action",
        estimation_id=estimation_id,
        step=step,
        agent=agent,
        action=action,
        tool=None,
        outcome="ok",
        allowed=sorted(allowed_tools(agent)),
        result_summary=summary[:200],
        duration_ms=duration_ms,
    )
    return {
        "step": step,
        "agent": agent,
        "action": action,
        "tool": None,
        "outcome": "ok",
        "summary": summary[:200],
        "args_digest": None,
        "duration_ms": duration_ms,
    }


def record_human_action(*, step: int, summary: str, estimation_id: str | None) -> AgentContribution:
    """Audit the reviewer's decision, so the trail has no gap."""
    logger.info(
        "agent_action",
        estimation_id=estimation_id,
        step=step,
        agent="human",
        action="review_decision",
        tool=None,
        outcome="ok",
        allowed=[],
        result_summary=summary[:200],
        duration_ms=None,
    )
    return {
        "step": step,
        "agent": "human",
        "action": "review_decision",
        "tool": None,
        "outcome": "ok",
        "summary": summary[:200],
        "args_digest": None,
        "duration_ms": None,
    }


def _summarise(result: dict[str, Any]) -> str:
    if "error" in result:
        return f"error: {result['error']}"[:200]
    if "summary" in result:
        return str(result["summary"])[:200]
    if "items" in result:
        return f"{result.get('count', len(result['items']))} items for {result.get('query')!r}"[:200]
    return "ok"


async def guarded_call(
    agent: str,
    tool: str,
    args: BaseModel,
    *,
    registry: ToolRegistry,
    step: int,
    estimation_id: str | None,
    strict: bool = False,
) -> tuple[dict[str, Any], AgentContribution]:
    """Check the privilege, execute the tool and audit the call.

    Returns `(result, contribution)`. A denied call returns
    `{"error": "privilege_denied", ...}` unless `strict` is set, in which case
    it raises `PrivilegeViolation`. A tool that fails returns
    `{"error": <exception type>, ...}`: one failed call must not sink the run."""
    started = perf_counter()
    digest = _digest(args)
    allowed = allowed_tools(agent)

    if tool not in allowed:
        violation = PrivilegeViolation(agent, tool, allowed)
        logger.error(
            "agent_privilege_denied",
            estimation_id=estimation_id,
            step=step,
            agent=agent,
            tool=tool,
            allowed=sorted(allowed),
            args_digest=digest,
        )
        contribution: AgentContribution = {
            "step": step,
            "agent": agent,
            "action": f"tool:{tool}",
            "tool": tool,
            "outcome": "denied",
            "summary": str(violation),
            "args_digest": digest,
            "duration_ms": _elapsed_ms(started),
        }
        if strict:
            raise violation
        return {"error": "privilege_denied", "summary": str(violation)}, contribution

    try:
        result = await registry[tool](args)
        outcome = "ok"
    except Exception as exc:  # noqa: BLE001 - a failed tool call must not sink the run
        result = {"error": type(exc).__name__, "summary": str(exc)[:200]}
        outcome = "error"

    summary = _summarise(result)
    duration_ms = _elapsed_ms(started)
    logger.info(
        "agent_action",
        estimation_id=estimation_id,
        step=step,
        agent=agent,
        action=f"tool:{tool}",
        tool=tool,
        outcome=outcome,
        allowed=sorted(allowed),
        args_digest=digest,
        result_summary=summary,
        duration_ms=duration_ms,
    )
    return result, {
        "step": step,
        "agent": agent,
        "action": f"tool:{tool}",
        "tool": tool,
        "outcome": outcome,
        "summary": summary,
        "args_digest": digest,
        "duration_ms": duration_ms,
    }
