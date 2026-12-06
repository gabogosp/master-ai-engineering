"""Lifecycle and execution helpers of the multi-agent graph.

It shares the connection pool and the checkpointer of the sequential graph
(one `checkpoints` table). Thread ids carry a prefix so that the same id used
on both flows can never mix two incompatible states in one thread.
"""

import asyncio
from typing import Any
from uuid import uuid4

import logfire
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot

from app.config import settings
from app.graph.runtime import GraphRuntime, runtime
from app.multiagent.build import build_agent_graph
from app.multiagent.deps import agent_dependencies
from app.multiagent.schemas import AgentRunResponse, PendingReview, ReviewDecision
from app.multiagent.state import privilege_violations

THREAD_PREFIX = "agents:"


def thread_config(estimation_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": f"{THREAD_PREFIX}{estimation_id}"}}


class AgentRuntime:
    def __init__(self, base: GraphRuntime) -> None:
        self._base = base
        self._graph: CompiledStateGraph | None = None
        self._lock = asyncio.Lock()

    async def graph(self) -> CompiledStateGraph:
        async with self._lock:
            if self._graph is None:
                saver, deps = await self._base.shared()
                self._graph = build_agent_graph(saver, agent_dependencies(deps, settings))
        return self._graph


agent_runtime = AgentRuntime(runtime)


async def get_agent_runtime() -> AgentRuntime:
    """FastAPI dependency (overridable in tests)."""
    return agent_runtime


async def start_run(graph: CompiledStateGraph, transcript: str) -> str:
    """Run until the estimate is done or the review gate pauses it."""
    estimation_id = str(uuid4())
    with logfire.span("multi-agent run {estimation_id}", estimation_id=estimation_id):
        await graph.ainvoke({"transcript": transcript, "estimation_id": estimation_id}, thread_config(estimation_id))
    return estimation_id


async def resume_run(graph: CompiledStateGraph, estimation_id: str, decision: ReviewDecision) -> None:
    """Continue a paused run from its checkpoint with the reviewer's decision."""
    with logfire.span("multi-agent resume {estimation_id}", estimation_id=estimation_id):
        await graph.ainvoke(Command(resume=decision.model_dump()), thread_config(estimation_id))


def build_response(estimation_id: str, snapshot: StateSnapshot) -> AgentRunResponse:
    values = dict(snapshot.values or {})
    paused = bool(snapshot.next)
    pending = None
    if paused and snapshot.interrupts:
        payload = snapshot.interrupts[0].value or {}
        pending = PendingReview(
            reasons=payload.get("reasons", []),
            confidence=payload.get("confidence"),
            threshold=payload.get("threshold", settings.multiagent_confidence_threshold),
            estimate=payload.get("estimate"),
            validation=payload.get("validation"),
        )
    # Derived, never stored: while paused the gate is mid-execution.
    status = "awaiting_human_review" if pending else (values.get("status") or "needs_review")
    return AgentRunResponse(
        estimation_id=estimation_id,
        state="paused" if paused else "completed",
        status=status,
        pending_review=pending,
        estimate=values.get("estimate"),
        confidence=values.get("confidence"),
        validation=values.get("validation"),
        requirements=values.get("requirements", []),
        components=list(values.get("components", [])),
        human_decision=values.get("human_decision"),
        routing_history=values.get("routing_history", []),
        agent_contributions=values.get("agent_contributions", []),
        privilege_violations=privilege_violations(values),
        errors=values.get("errors", []),
    )
