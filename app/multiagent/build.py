"""Wiring of the multi-agent graph.

START -> supervisor -> (requirements_extractor | budget_searcher |
                        estimate_generator | coherence_validator) -> supervisor
                    -> human_review_gate -> END

Every specialist hands control back to the supervisor; the supervisor sends
the run to the review gate when the work is done. The destinations of the
supervisor are declared here because its routing is decided at run time.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.multiagent.agents import budget_searcher, coherence_validator, estimate_generator, requirements_extractor
from app.multiagent.deps import AgentDependencies
from app.multiagent.gate import human_review_gate
from app.multiagent.state import MultiAgentState
from app.multiagent.supervisor import LADDER, REVIEW_GATE, supervisor

def _bind(node: Callable[[MultiAgentState, AgentDependencies], Awaitable[Any]], deps: AgentDependencies):
    """Close a node over its dependencies.

    The annotation of `state` matters: LangGraph derives the fields a node can
    see from it, so it must be the extended state, not the base one."""

    async def bound(state: MultiAgentState) -> Any:
        return await node(state, deps)

    bound.__name__ = node.__name__
    return bound


AGENTS = {
    "requirements_extractor": requirements_extractor,
    "budget_searcher": budget_searcher,
    "estimate_generator": estimate_generator,
    "coherence_validator": coherence_validator,
}


def build_agent_graph(checkpointer: Any, deps: AgentDependencies) -> CompiledStateGraph:
    builder = StateGraph(MultiAgentState)
    builder.add_node("supervisor", _bind(supervisor, deps), destinations=(*LADDER, REVIEW_GATE))
    for name, agent in AGENTS.items():
        builder.add_node(name, _bind(agent, deps))
    builder.add_node(REVIEW_GATE, _bind(human_review_gate, deps))

    builder.add_edge(START, "supervisor")
    for name in AGENTS:
        builder.add_edge(name, "supervisor")
    builder.add_edge(REVIEW_GATE, END)
    return builder.compile(checkpointer=checkpointer)
