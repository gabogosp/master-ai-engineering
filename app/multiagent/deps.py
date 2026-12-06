"""Collaborators of the multi-agent flow.

`AgentDependencies` extends the dependencies of the estimation graph with the
tool registry (what each tool does when called), the router settings and the
thresholds of the human review gate."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.agent.schemas import CalculateEstimateArgs, SearchBudgetsArgs, ValidateEstimateArgs
from app.agent.tools import calculate_estimate, search_budgets, validate_estimate
from app.config import Settings
from app.graph.nodes import GraphDependencies
from app.multiagent.privilege import CALCULATE_ESTIMATE, SEARCH_BUDGETS, VALIDATE_ESTIMATE, ToolRegistry


@dataclass
class AgentDependencies(GraphDependencies):
    tools: ToolRegistry = field(default_factory=dict)
    router: str = "llm"
    router_model: str = "gpt-5-mini"
    router_effort: str = "minimal"
    max_steps: int = 8
    privilege_strict: bool = False
    confidence_threshold: float = 0.6
    max_unbudgeted: int = 0


def build_tool_registry(
    session_factory: Callable[[], Any], embed_one: Callable[[str], list[float]], retrieve_fn: Callable[..., Awaitable[Any]]
) -> ToolRegistry:
    """The three business tools, in the uniform shape `guarded_call` expects."""

    async def search(args: SearchBudgetsArgs) -> dict[str, Any]:
        async with session_factory() as session:
            return await search_budgets(session, args, embed_one=embed_one, retrieve_fn=retrieve_fn)

    async def calculate(args: CalculateEstimateArgs) -> dict[str, Any]:
        return calculate_estimate(args)

    async def validate(args: ValidateEstimateArgs) -> dict[str, Any]:
        return validate_estimate(args)

    return {SEARCH_BUDGETS: search, CALCULATE_ESTIMATE: calculate, VALIDATE_ESTIMATE: validate}


def agent_dependencies(base: GraphDependencies, settings: Settings) -> AgentDependencies:
    """Build the dependencies of the multi-agent flow on top of the graph's."""
    return AgentDependencies(
        client=base.client,
        session_factory=base.session_factory,
        embed_one=base.embed_one,
        model=base.model,
        effort=base.effort,
        matches_per_component=base.matches_per_component,
        retrieve_fn=base.retrieve_fn,
        tools=build_tool_registry(base.session_factory, base.embed_one, base.retrieve_fn),
        router=settings.multiagent_router,
        router_model=settings.multiagent_router_model,
        router_effort=settings.multiagent_router_effort,
        max_steps=settings.multiagent_max_steps,
        privilege_strict=settings.multiagent_privilege_strict,
        confidence_threshold=settings.multiagent_confidence_threshold,
        max_unbudgeted=settings.multiagent_max_unbudgeted,
    )
