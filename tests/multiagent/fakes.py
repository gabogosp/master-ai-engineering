"""Stand-ins for the model and the retrieval layer of the multi-agent flow."""

from types import SimpleNamespace as NS
from typing import Any

from app.graph.schemas import (
    ClassifiedComponent,
    ComponentsOutput,
    ReferenceSelection,
    RequirementsOutput,
    SelectionOutput,
)
from app.multiagent.deps import AgentDependencies, build_tool_registry
from app.multiagent.schemas import SupervisorDecision
from tests.graph.fakes import CORE_CHUNKS, chunk, fake_session, retrieval

SAP_CHUNKS = [chunk(3, "BUD-3", "SAP connector", 300.0)]
BY_QUERY = {"orders api": CORE_CHUNKS, "sap integration": SAP_CHUNKS}

LADDER_SCRIPT = [
    SupervisorDecision(next_agent="requirements_extractor", reason="nothing extracted yet"),
    SupervisorDecision(next_agent="budget_searcher", reason="components exist, no search yet"),
    SupervisorDecision(next_agent="estimate_generator", reason="search done"),
    SupervisorDecision(next_agent="coherence_validator", reason="estimate exists"),
    SupervisorDecision(next_agent="finish", reason="estimate validated"),
]


class ScriptedResponses:
    """Structured outputs by type; supervisor decisions come from a queue."""

    def __init__(self, outputs: dict[type, Any], script: list[Any]) -> None:
        self.outputs, self.script = outputs, list(script)
        self.calls: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> NS:
        self.calls.append(kwargs)
        if kwargs["text_format"] is SupervisorDecision:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return NS(output_parsed=item)
        return NS(output_parsed=self.outputs.get(kwargs["text_format"]))


class ScriptedClient:
    def __init__(self, outputs: dict[type, Any], script: list[Any]) -> None:
        self.responses = ScriptedResponses(outputs, script)

    def router_calls(self) -> int:
        return sum(1 for c in self.responses.calls if c["text_format"] is SupervisorDecision)


def grounded_outputs() -> dict[type, Any]:
    """Both components get comparable references, so nothing triggers a review."""
    return {
        RequirementsOutput: RequirementsOutput(requirements=["Order API", "SAP integration"]),
        ComponentsOutput: ComponentsOutput(
            components=[
                ClassifiedComponent(name="Core API", category="backend", search_query="orders api"),
                ClassifiedComponent(name="SAP sync", category="integration", search_query="sap integration"),
            ]
        ),
        SelectionOutput: SelectionOutput(
            selections=[
                ReferenceSelection(component="Core API", selected_positions=[1, 2], rationale="fits"),
                ReferenceSelection(component="SAP sync", selected_positions=[1], rationale="same system"),
            ],
            assumptions=["Cloud hosting"],
        ),
    }


def ungrounded_outputs() -> dict[type, Any]:
    """The SAP component has no comparable reference: confidence 0.4, below the threshold."""
    outputs = grounded_outputs()
    outputs[SelectionOutput] = SelectionOutput(
        selections=[
            ReferenceSelection(component="Core API", selected_positions=[1, 2], rationale="fits"),
            ReferenceSelection(component="SAP sync", selected_positions=[], rationale="none comparable"),
        ],
        assumptions=[],
    )
    return outputs


def make_agent_deps(
    outputs: dict[type, Any] | None = None,
    script: list[Any] | None = None,
    by_query: dict[str, Any] | None = None,
    **overrides: Any,
) -> tuple[AgentDependencies, ScriptedClient]:
    client = ScriptedClient(outputs or grounded_outputs(), LADDER_SCRIPT if script is None else script)
    retrieve_fn = retrieval(BY_QUERY if by_query is None else by_query)
    embed = lambda _text: [0.1]  # noqa: E731
    fields: dict[str, Any] = {
        "client": client,
        "session_factory": fake_session,
        "embed_one": embed,
        "model": "m",
        "effort": "low",
        "matches_per_component": 4,
        "retrieve_fn": retrieve_fn,
        "tools": build_tool_registry(fake_session, embed, retrieve_fn),
        "router_model": "r",
    }
    fields.update(overrides)
    return AgentDependencies(**fields), client
