"""Wiring of the estimation graph.

START -> extract_requirements -> classify_components -> search_budgets
      -> generate_estimate -> validate_and_consolidate -> (validated | needs_review) -> END
"""

from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.nodes import (
    GraphDependencies,
    classify_components,
    extract_requirements,
    generate_estimate,
    mark_needs_review,
    mark_validated,
    route_after_validation,
    search_budgets_node,
    validate_and_consolidate,
)
from app.graph.state import EstimationState

Node = Callable[[EstimationState, GraphDependencies], Awaitable[dict[str, Any]]]


def _bind(node: Node, deps: GraphDependencies) -> Callable[[EstimationState], Awaitable[dict[str, Any]]]:
    async def bound(state: EstimationState) -> dict[str, Any]:
        return await node(state, deps)

    bound.__name__ = node.__name__
    return bound


def build_graph(checkpointer: Any, deps: GraphDependencies) -> CompiledStateGraph:
    builder = StateGraph(EstimationState)
    builder.add_node("extract_requirements", _bind(extract_requirements, deps))
    builder.add_node("classify_components", _bind(classify_components, deps))
    builder.add_node("search_budgets", _bind(search_budgets_node, deps))  # sequential for now
    builder.add_node("generate_estimate", _bind(generate_estimate, deps))
    builder.add_node("validate_and_consolidate", _bind(validate_and_consolidate, deps))
    builder.add_node("mark_validated", mark_validated)
    builder.add_node("mark_needs_review", mark_needs_review)

    builder.add_edge(START, "extract_requirements")
    builder.add_edge("extract_requirements", "classify_components")
    builder.add_edge("classify_components", "search_budgets")
    builder.add_edge("search_budgets", "generate_estimate")
    builder.add_edge("generate_estimate", "validate_and_consolidate")
    builder.add_conditional_edges(
        "validate_and_consolidate",
        route_after_validation,
        {"mark_validated": "mark_validated", "mark_needs_review": "mark_needs_review"},
    )
    builder.add_edge("mark_validated", END)
    builder.add_edge("mark_needs_review", END)
    return builder.compile(checkpointer=checkpointer)
