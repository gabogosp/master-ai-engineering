"""The specialist agents.

Each agent is a function from the shared state to a partial update. What an
agent may call is declared in `privilege.py`; every tool call goes through
`guarded_call`, so a call outside the declaration is refused and recorded.

* requirements_extractor: model only. Requirements and components.
* budget_searcher: `search_budgets`, once per component.
* estimate_generator: the model picks comparable references; the hours come
  from `calculate_estimate`.
* coherence_validator: `validate_estimate`. It writes facts (confidence,
  whether anything is out of range, how many components have precedent); the
  review gate decides what those facts mean.
"""

from time import perf_counter
from typing import Any

import logfire
import structlog

from app.agent.schemas import SearchBudgetsArgs
from app.graph.nodes import (
    NO_COMPONENTS_VALIDATION,
    assemble_estimate,
    calculation_args,
    classify_components,
    consolidate_estimate,
    extract_requirements,
    matches_from_items,
    select_references,
    validation_args,
)
from app.graph.state import BudgetMatch
from app.multiagent.deps import AgentDependencies
from app.multiagent.privilege import (
    CALCULATE_ESTIMATE,
    SEARCH_BUDGETS,
    VALIDATE_ESTIMATE,
    guarded_call,
    record_model_action,
)
from app.multiagent.state import AgentContribution, MultiAgentState

logger = structlog.get_logger(__name__)

# Validation codes that mean the numbers are not plausible against the history.
OUT_OF_RANGE_CODES = frozenset({"outside_reference_range", "implausible_component", "implausible_total"})
# Each validation issue lowers the confidence by this much. A component without
# reference counts twice on purpose: it lowers the share of grounded components
# and, being costed at zero, leaves a known hole in the total.
ISSUE_PENALTY = 0.1


def current_step(state: MultiAgentState) -> int:
    """Index of the supervisor decision that dispatched the running agent."""
    return max(int(state.get("supervisor_steps") or 0) - 1, 0)


def _ms(started: float) -> int:
    return int((perf_counter() - started) * 1000)


# --- requirements_extractor -------------------------------------------------------
async def requirements_extractor(state: MultiAgentState, deps: AgentDependencies) -> dict[str, Any]:
    with logfire.span("agent: requirements_extractor"):
        step, estimation_id = current_step(state), state.get("estimation_id")
        started = perf_counter()
        update = await extract_requirements(state, deps)
        contributions: list[AgentContribution] = [
            record_model_action(
                "requirements_extractor",
                "extract_requirements",
                step=step,
                estimation_id=estimation_id,
                summary=f"{len(update['requirements'])} requirements extracted",
                duration_ms=_ms(started),
            )
        ]
        started = perf_counter()
        classified = await classify_components({**state, **update}, deps)
        names = ", ".join(c["name"] for c in classified["components"])
        contributions.append(
            record_model_action(
                "requirements_extractor",
                "classify_components",
                step=step,
                estimation_id=estimation_id,
                summary=f"{len(classified['components'])} components: {names}",
                duration_ms=_ms(started),
            )
        )
        return {**update, **classified, "agent_contributions": contributions}


# --- budget_searcher ----------------------------------------------------------------
async def budget_searcher(state: MultiAgentState, deps: AgentDependencies) -> dict[str, Any]:
    with logfire.span("agent: budget_searcher") as span:
        step, estimation_id = current_step(state), state.get("estimation_id")
        matches: list[BudgetMatch] = []
        errors: list[str] = []
        contributions: list[AgentContribution] = []
        for component in state.get("components", []):
            with logfire.span("search component {name}", name=component["name"]) as component_span:
                result, contribution = await guarded_call(
                    "budget_searcher",
                    SEARCH_BUDGETS,
                    SearchBudgetsArgs(query=component["search_query"]),
                    registry=deps.tools,
                    step=step,
                    estimation_id=estimation_id,
                    strict=deps.privilege_strict,
                )
                contributions.append(contribution)
                if "error" in result:
                    errors.append(f"Search failed for '{component['name']}': {result['error']}.")
                    component_span.set_attribute("matches_count", 0)
                    continue
                found = matches_from_items(component["name"], result["items"], deps.matches_per_component)
                matches.extend(found)
                component_span.set_attribute("matches_count", len(found))
        span.set_attribute("matches_count", len(matches))
        return {"budget_matches": matches, "errors": errors, "agent_contributions": contributions}


# --- estimate_generator -------------------------------------------------------------
async def estimate_generator(state: MultiAgentState, deps: AgentDependencies) -> dict[str, Any]:
    with logfire.span("agent: estimate_generator") as span:
        step, estimation_id = current_step(state), state.get("estimation_id")
        components = state.get("components", [])
        contributions: list[AgentContribution] = []

        started = perf_counter()
        selected, assumptions, errors = await select_references(state, deps)
        if state.get("budget_matches"):
            contributions.append(
                record_model_action(
                    "estimate_generator",
                    "select_references",
                    step=step,
                    estimation_id=estimation_id,
                    summary=f"references selected for {len(selected)} of {len(components)} components",
                    duration_ms=_ms(started),
                )
            )

        calculation: dict[str, Any] = {"components": []}
        if components:
            calculation, contribution = await guarded_call(
                "estimate_generator",
                CALCULATE_ESTIMATE,
                calculation_args(components, selected),
                registry=deps.tools,
                step=step,
                estimation_id=estimation_id,
                strict=deps.privilege_strict,
            )
            contributions.append(contribution)
            if "error" in calculation:
                errors.append(f"The hours could not be calculated: {calculation['error']}.")
                # Without the calculation no component can be priced: all of them stay unbudgeted.
                calculation = {
                    "components": [
                        {"name": c["name"], "estimated_hours": 0.0, "unbudgeted": True} for c in components
                    ]
                }
        estimate = assemble_estimate(components, selected, calculation, assumptions)
        span.set_attribute("total_hours", estimate["total_hours"])
        span.set_attribute("unbudgeted_components", len(estimate["unbudgeted_components"]))
        return {"estimate": estimate, "errors": errors, "agent_contributions": contributions}


# --- coherence_validator ------------------------------------------------------------
def confidence_signals(estimate: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
    """Facts about how well grounded the estimate is.

    confidence = share of components with references, minus a penalty per
    validation issue, clamped to [0, 1]."""
    components = estimate.get("components", [])
    if not components:
        return {"confidence": 0.0, "out_of_range": False, "grounded_components": 0}
    grounded = sum(1 for c in components if c["has_references"])
    issues = validation.get("issues", [])
    confidence = max(0.0, min(1.0, grounded / len(components) - ISSUE_PENALTY * len(issues)))
    return {
        "confidence": round(confidence, 2),
        "out_of_range": any(i["code"] in OUT_OF_RANGE_CODES for i in issues),
        "grounded_components": grounded,
    }


async def coherence_validator(state: MultiAgentState, deps: AgentDependencies) -> dict[str, Any]:
    with logfire.span("agent: coherence_validator") as span:
        step, estimation_id = current_step(state), state.get("estimation_id")
        estimate = consolidate_estimate(state)
        contributions: list[AgentContribution] = []
        if not estimate["components"]:
            validation = NO_COMPONENTS_VALIDATION
        else:
            validation, contribution = await guarded_call(
                "coherence_validator",
                VALIDATE_ESTIMATE,
                validation_args(estimate),
                registry=deps.tools,
                step=step,
                estimation_id=estimation_id,
                strict=deps.privilege_strict,
            )
            contributions.append(contribution)
            if "error" in validation:
                validation = {
                    "valid": False,
                    "issues": [
                        {"component": None, "code": "validation_unavailable", "message": validation["summary"]}
                    ],
                    "summary": "validation unavailable",
                }
        signals = confidence_signals(estimate, validation)
        span.set_attribute("valid", validation["valid"])
        span.set_attribute("confidence", signals["confidence"])
        return {
            "estimate": estimate,
            "validation": validation,
            **signals,
            "agent_contributions": contributions,
        }
