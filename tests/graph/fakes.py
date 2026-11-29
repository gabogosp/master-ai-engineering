"""Stand-ins for the OpenAI client and the retrieval layer, so the graph can be
run end to end without network or database."""

from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from typing import Any

from app.embedding_pipeline.retrieval import RetrievedChunk
from app.graph.nodes import GraphDependencies
from app.graph.schemas import (
    ClassifiedComponent,
    ComponentsOutput,
    ReferenceSelection,
    RequirementsOutput,
    SelectionOutput,
)


class FakeResponses:
    """Returns a prepared structured output per requested output type."""

    def __init__(self, outputs: dict[type, Any]) -> None:
        self.outputs = outputs
        self.calls: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> NS:
        self.calls.append(kwargs)
        return NS(output_parsed=self.outputs.get(kwargs["text_format"]))


class FakeClient:
    def __init__(self, outputs: dict[type, Any]) -> None:
        self.responses = FakeResponses(outputs)


def chunk(chunk_id: int, budget_id: str, component: str, hours: float | None) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        document_id=1,
        chunk_type="budget_component",
        content=f"Component: {component}\nDescription: {component} description",
        metadata={"budget_id": budget_id, "client_sector": "finance", "year": 2024, "estimated_hours": hours},
        distance=0.2,
    )


def retrieval(by_query: dict[str, list[RetrievedChunk]], calls: list[str] | None = None):
    async def retrieve_fn(session, *, query_text, **kwargs):
        if calls is not None:
            calls.append(query_text)
        return by_query.get(query_text, []), {}

    return retrieve_fn


@asynccontextmanager
async def fake_session():
    yield object()


def default_outputs(*, selected: list[int] | None = None) -> dict[type, Any]:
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
                ReferenceSelection(
                    component="Core API", selected_positions=selected if selected is not None else [1, 2], rationale="fits"
                ),
                ReferenceSelection(component="SAP sync", selected_positions=[], rationale="none comparable"),
            ],
            assumptions=["Cloud hosting"],
        ),
    }


def make_deps(outputs: dict[type, Any], by_query: dict[str, list[RetrievedChunk]], calls: list[str] | None = None):
    client = FakeClient(outputs)
    deps = GraphDependencies(
        client=client,
        session_factory=fake_session,
        embed_one=lambda _text: [0.1],
        model="m",
        effort="low",
        matches_per_component=4,
        retrieve_fn=retrieval(by_query, calls),
    )
    return deps, client


CORE_CHUNKS = [chunk(1, "BUD-1", "Orders API", 100.0), chunk(2, "BUD-2", "Catalog API", 200.0)]
