"""Nodes of the estimation graph.

Each node receives the whole state and returns a partial update; the reducers
declared in `EstimationState` merge it. Collaborators (OpenAI client, database
session factory, embedder) arrive through `GraphDependencies`, so the nodes
can be exercised without network or database.

The LLM only decides things that need judgement (what the client asked for,
how it splits into components, which past lines are comparable). Every hour
figure comes from deterministic code.
"""

from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import logfire
import structlog
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.schemas import (
    CalculateEstimateArgs,
    ComponentReferences,
    ComponentToValidate,
    SearchBudgetsArgs,
    ValidateEstimateArgs,
)
from app.agent.tools import calculate_estimate, search_budgets, validate_estimate
from app.embedding_pipeline.retrieval import retrieve
from app.graph.schemas import ComponentsOutput, RequirementsOutput, SelectionOutput
from app.graph.state import BudgetMatch, Component, EstimationState
from app.prompts.loader import render_graph_prompt

logger = structlog.get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

PREVIEW_CHARS = 160


def _normalize(name: str) -> str:
    """Component names come back from the model; compare them leniently."""
    return " ".join(name.lower().split())


class GraphError(RuntimeError):
    """A step could not produce what the rest of the flow needs."""


@dataclass
class GraphDependencies:
    client: Any
    session_factory: Callable[[], AbstractAsyncContextManager[AsyncSession]]
    embed_one: Callable[[str], list[float]]
    model: str
    effort: str
    matches_per_component: int
    retrieve_fn: Callable[..., Awaitable[Any]] = retrieve


async def _parse(deps: GraphDependencies, *, instructions: str, user_input: str, output_type: type[T]) -> T:
    response = await deps.client.responses.parse(
        model=deps.model,
        instructions=instructions,
        input=user_input,
        text_format=output_type,
        reasoning={"effort": deps.effort},
    )
    parsed = response.output_parsed
    if parsed is None:
        raise GraphError(f"The model returned no structured output for {output_type.__name__}.")
    return parsed


# --- 1. extract_requirements ---------------------------------------------------
async def extract_requirements(state: EstimationState, deps: GraphDependencies) -> dict[str, Any]:
    with logfire.span("node: extract_requirements") as span:
        parsed = await _parse(
            deps,
            instructions=render_graph_prompt("extract_requirements"),
            user_input=state["transcript"],
            output_type=RequirementsOutput,
        )
        requirements = [r.strip() for r in parsed.requirements if r.strip()]
        span.set_attribute("requirements_count", len(requirements))
        return {"requirements": requirements}


# --- 2. classify_components ----------------------------------------------------
async def classify_components(state: EstimationState, deps: GraphDependencies) -> dict[str, Any]:
    with logfire.span("node: classify_components") as span:
        requirements = state.get("requirements", [])
        if not requirements:
            span.set_attribute("components_count", 0)
            return {"components": [], "errors": ["No requirements were extracted from the transcript."]}
        numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(requirements, start=1))
        parsed = await _parse(
            deps,
            instructions=render_graph_prompt("classify_components"),
            user_input=numbered,
            output_type=ComponentsOutput,
        )
        components: list[Component] = [
            {"name": c.name.strip(), "category": c.category, "search_query": c.search_query.strip()}
            for c in parsed.components
            if c.name.strip() and c.search_query.strip()
        ]
        span.set_attribute("components_count", len(components))
        return {"components": components}


def matches_from_items(component_name: str, items: list[dict[str, Any]], limit: int) -> list[BudgetMatch]:
    """Turn the items returned by the search into ranked references, dropping
    those that carry no hours."""
    usable = [item for item in items if item.get("estimated_hours") is not None][:limit]
    return [
        {
            "component": component_name,
            "reference_budget_id": str(item["budget_id"]),
            "hours": float(item["estimated_hours"]),
            "rank": rank,
            "summary": f"{item['component'] or 'component'}: {(item['content_preview'] or '')[:PREVIEW_CHARS]}",
        }
        for rank, item in enumerate(usable, start=1)
    ]


# --- 3. search_budgets -----------------------------------------------------------
async def search_budgets_node(state: EstimationState, deps: GraphDependencies) -> dict[str, Any]:
    """Retrieve reference budgets for every component, one after the other."""
    matches: list[BudgetMatch] = []
    errors: list[str] = []
    with logfire.span("node: search_budgets") as span:
        for component in state.get("components", []):
            with logfire.span("search component {name}", name=component["name"]) as component_span:
                try:
                    async with deps.session_factory() as session:
                        result = await search_budgets(
                            session,
                            SearchBudgetsArgs(query=component["search_query"]),
                            embed_one=deps.embed_one,
                            retrieve_fn=deps.retrieve_fn,
                        )
                except Exception as exc:  # noqa: BLE001 - one failed search must not sink the run
                    logger.warning("graph_search_failed", component=component["name"], error_type=type(exc).__name__)
                    errors.append(f"Search failed for '{component['name']}': {type(exc).__name__}.")
                    component_span.set_attribute("matches_count", 0)
                    continue
                found = matches_from_items(component["name"], result["items"], deps.matches_per_component)
                matches.extend(found)
                component_span.set_attribute("matches_count", len(found))
        span.set_attribute("matches_count", len(matches))
        return {"budget_matches": matches, "errors": errors}


# --- 4. generate_estimate --------------------------------------------------------
def _candidates_text(components: list[Component], matches: list[BudgetMatch]) -> str:
    blocks: list[str] = []
    for component in components:
        candidates = [m for m in matches if m["component"] == component["name"]]
        lines = [
            f"## Component: {component['name']}",
            f"Category: {component['category']}",
            f"Needs: {component['search_query']}",
        ]
        if candidates:
            lines.append("Candidates:")
            lines += [
                f"{m['rank']}. {m['summary']} [budget {m['reference_budget_id']}, {m['hours']:g} h]" for m in candidates
            ]
        else:
            lines.append("Candidates: none were found.")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


SelectedReferences = dict[str, tuple[list[BudgetMatch], str]]


async def select_references(state: EstimationState, deps: GraphDependencies) -> tuple[SelectedReferences, list[str], list[str]]:
    """Ask the model which candidates are comparable for each component.

    Returns the chosen references per component (with the model's rationale),
    the assumptions it stated and the non-fatal problems found in its answer."""
    components = state.get("components", [])
    matches = state.get("budget_matches", [])
    errors: list[str] = []
    selected_by_component: SelectedReferences = {}
    assumptions: list[str] = []

    if components and matches:
        parsed = await _parse(
            deps,
            instructions=render_graph_prompt("select_references", matches_per_component=deps.matches_per_component),
            user_input=_candidates_text(components, matches),
            output_type=SelectionOutput,
        )
        assumptions = [a.strip() for a in parsed.assumptions if a.strip()]
        canonical = {_normalize(c["name"]): c["name"] for c in components}
        for selection in parsed.selections:
            name = canonical.get(_normalize(selection.component))
            candidates = {m["rank"]: m for m in matches if m["component"] == name}
            if name is None:
                errors.append(f"The selection named an unknown component: '{selection.component}'.")
                continue
            chosen: list[BudgetMatch] = []
            for position in dict.fromkeys(selection.selected_positions):
                if position in candidates:
                    chosen.append(candidates[position])
                else:
                    errors.append(f"Position {position} does not exist for '{selection.component}'.")
            selected_by_component[name] = (chosen, selection.rationale.strip())
    return selected_by_component, assumptions, errors


def calculation_args(components: list[Component], selected_by_component: SelectedReferences) -> CalculateEstimateArgs:
    return CalculateEstimateArgs(
        components=[
            ComponentReferences(
                name=c["name"],
                reference_amounts=[m["hours"] for m in selected_by_component.get(c["name"], ([], ""))[0]],
            )
            for c in components
        ]
    )


def assemble_estimate(
    components: list[Component],
    selected_by_component: SelectedReferences,
    calculation: dict[str, Any],
    assumptions: list[str],
) -> dict[str, Any]:
    """Join the selected references with the deterministic calculation."""
    by_name = {row["name"]: row for row in calculation["components"]}
    priced: list[dict[str, Any]] = []
    for component in components:
        chosen, rationale = selected_by_component.get(component["name"], ([], ""))
        row = by_name[component["name"]]
        priced.append(
            {
                "name": component["name"],
                "category": component["category"],
                "hours": row["estimated_hours"],
                "reference_budget_ids": list(dict.fromkeys(m["reference_budget_id"] for m in chosen)),
                "reference_hours": [m["hours"] for m in chosen],
                "rationale": rationale or "No comparable reference was found.",
                "has_references": not row["unbudgeted"],
            }
        )
    return {
        "components": priced,
        "total_hours": round(sum(c["hours"] for c in priced), 1),
        "unbudgeted_components": [c["name"] for c in priced if not c["has_references"]],
        "assumptions": assumptions,
    }


async def generate_estimate(state: EstimationState, deps: GraphDependencies) -> dict[str, Any]:
    """Pick the comparable references (LLM) and price each component from them
    (deterministic: median of the selected hours plus the contingency)."""
    with logfire.span("node: generate_estimate") as span:
        components = state.get("components", [])
        selected, assumptions, errors = await select_references(state, deps)
        calculation = calculate_estimate(calculation_args(components, selected)) if components else {"components": []}
        estimate = assemble_estimate(components, selected, calculation, assumptions)
        span.set_attribute("total_hours", estimate["total_hours"])
        span.set_attribute("unbudgeted_components", len(estimate["unbudgeted_components"]))
        return {"estimate": estimate, "errors": errors}


# --- 5. validate_and_consolidate -----------------------------------------------
NO_COMPONENTS_VALIDATION: dict[str, Any] = {
    "valid": False,
    "issues": [{"component": None, "code": "no_components", "message": "No component to estimate."}],
    "summary": "1 issue(s): no_components",
}


def consolidate_estimate(state: EstimationState) -> dict[str, Any]:
    """The estimate with its total recomputed from the components."""
    estimate = dict(state.get("estimate") or {"components": [], "total_hours": 0.0})
    estimate["total_hours"] = round(sum(c["hours"] for c in estimate.get("components", [])), 1)
    return estimate


def validation_args(estimate: dict[str, Any]) -> ValidateEstimateArgs:
    return ValidateEstimateArgs(
        components=[
            ComponentToValidate(name=c["name"], estimated_hours=c["hours"], reference_amounts=c["reference_hours"])
            for c in estimate["components"]
        ],
        total_hours=estimate["total_hours"],
    )


async def validate_and_consolidate(state: EstimationState, deps: GraphDependencies) -> dict[str, Any]:
    """Recompute the total from the components and run the deterministic checks.
    The outcome is recorded in `validation`; the routing that follows sets the
    final status."""
    with logfire.span("node: validate_and_consolidate") as span:
        estimate = consolidate_estimate(state)
        validation = validate_estimate(validation_args(estimate)) if estimate["components"] else NO_COMPONENTS_VALIDATION
        span.set_attribute("valid", validation["valid"])
        span.set_attribute("issues_count", len(validation["issues"]))
        return {"estimate": estimate, "validation": validation}


# --- Conditional edge and terminal nodes (status) ---------------------------------
def route_after_validation(state: EstimationState) -> Literal["mark_validated", "mark_needs_review"]:
    validation = state.get("validation") or {}
    return "mark_validated" if validation.get("valid") else "mark_needs_review"


async def mark_validated(state: EstimationState) -> dict[str, Any]:
    with logfire.span("node: mark_validated"):
        return {"status": "validated"}


async def mark_needs_review(state: EstimationState) -> dict[str, Any]:
    with logfire.span("node: mark_needs_review") as span:
        issues = (state.get("validation") or {}).get("issues", [])
        span.set_attribute("issues_count", len(issues))
        return {"status": "needs_review"}
