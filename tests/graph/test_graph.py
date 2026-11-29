import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.build import build_graph
from app.graph.nodes import (
    GraphError,
    classify_components,
    extract_requirements,
    generate_estimate,
    mark_needs_review,
    mark_validated,
    route_after_validation,
    search_budgets_node,
    validate_and_consolidate,
)
from app.graph.schemas import RequirementsOutput, SelectionOutput
from tests.graph.fakes import CORE_CHUNKS, chunk, default_outputs, make_deps

TRANSCRIPT = "A discovery meeting transcript, long enough to be a realistic input for the graph."
ORDER = [
    "extract_requirements",
    "classify_components",
    "search_budgets",
    "generate_estimate",
    "validate_and_consolidate",
]


async def _run(deps, thread_id="t1"):
    graph = build_graph(InMemorySaver(), deps)
    return graph, await graph.ainvoke({"transcript": TRANSCRIPT}, {"configurable": {"thread_id": thread_id}})


async def test_nodes_run_in_the_wired_order():
    deps, _ = make_deps(default_outputs(), {"orders api": CORE_CHUNKS})
    graph = build_graph(InMemorySaver(), deps)
    visited: list[str] = []
    async for update in graph.astream(
        {"transcript": TRANSCRIPT}, {"configurable": {"thread_id": "order"}}, stream_mode="updates"
    ):
        visited += list(update)
    assert visited[:5] == ORDER
    assert visited[-1] in {"mark_validated", "mark_needs_review"}


async def test_estimate_prices_components_from_selected_references_only():
    deps, _ = make_deps(default_outputs(selected=[1, 2]), {"orders api": CORE_CHUNKS})
    _, result = await _run(deps)
    core, sap = result["estimate"]["components"]
    # median(100, 200) = 150, plus the 15% contingency.
    assert core["hours"] == pytest.approx(172.5)
    assert core["reference_budget_ids"] == ["BUD-1", "BUD-2"]
    assert core["has_references"] is True
    # Nothing comparable selected: costed at zero and reported as unbudgeted.
    assert sap["hours"] == 0.0
    assert sap["has_references"] is False
    assert result["estimate"]["unbudgeted_components"] == ["SAP sync"]
    assert result["estimate"]["total_hours"] == pytest.approx(172.5)


async def test_unbudgeted_component_routes_to_needs_review():
    deps, _ = make_deps(default_outputs(), {"orders api": CORE_CHUNKS})
    _, result = await _run(deps)
    assert result["status"] == "needs_review"
    assert result["validation"]["valid"] is False
    assert any(issue["code"] == "no_reference" for issue in result["validation"]["issues"])


async def test_fully_referenced_estimate_routes_to_validated():
    outputs = default_outputs()
    outputs[SelectionOutput].selections[1].selected_positions = [1]
    deps, _ = make_deps(outputs, {"orders api": CORE_CHUNKS, "sap integration": [chunk(3, "BUD-3", "ERP sync", 80.0)]})
    _, result = await _run(deps)
    assert result["status"] == "validated"
    assert result["validation"] == {"valid": True, "issues": [], "summary": "valid: no issues found"}


async def test_budget_matches_accumulate_across_components():
    deps, _ = make_deps(
        default_outputs(), {"orders api": CORE_CHUNKS, "sap integration": [chunk(3, "BUD-3", "ERP sync", 80.0)]}
    )
    _, result = await _run(deps)
    matches = result["budget_matches"]
    assert [m["component"] for m in matches] == ["Core API", "Core API", "SAP sync"]
    assert [m["rank"] for m in matches] == [1, 2, 1]


async def test_components_are_searched_one_after_the_other():
    calls: list[str] = []
    deps, _ = make_deps(default_outputs(), {}, calls)
    await _run(deps)
    assert calls == ["orders api", "sap integration"]


async def test_chunks_without_recorded_hours_are_not_references():
    deps, _ = make_deps(default_outputs(), {"orders api": [chunk(1, "BUD-1", "Orders API", None)] + CORE_CHUNKS})
    state = {"components": [{"name": "Core API", "category": "backend", "search_query": "orders api"}]}
    update = await search_budgets_node(state, deps)
    assert [m["reference_budget_id"] for m in update["budget_matches"]] == ["BUD-1", "BUD-2"]


async def test_a_failing_search_is_recorded_and_the_run_continues():
    deps, _ = make_deps(default_outputs(), {"sap integration": [chunk(3, "BUD-3", "ERP sync", 80.0)]})

    async def flaky(session, *, query_text, **kwargs):
        if query_text == "orders api":
            raise ConnectionError("db down")
        return [chunk(3, "BUD-3", "ERP sync", 80.0)], {}

    deps.retrieve_fn = flaky
    _, result = await _run(deps)
    assert any("Search failed for 'Core API'" in e for e in result["errors"])
    assert [m["component"] for m in result["budget_matches"]] == ["SAP sync"]
    assert result["status"] == "needs_review"


async def test_invalid_selected_positions_are_dropped_and_reported():
    deps, _ = make_deps(default_outputs(selected=[1, 9]), {"orders api": CORE_CHUNKS})
    _, result = await _run(deps)
    assert result["estimate"]["components"][0]["reference_budget_ids"] == ["BUD-1"]
    assert any("Position 9 does not exist" in e for e in result["errors"])


async def test_no_candidates_skips_the_selection_call():
    deps, client = make_deps(default_outputs(), {})
    _, result = await _run(deps)
    assert SelectionOutput not in [c["text_format"] for c in client.responses.calls]
    assert result["estimate"]["total_hours"] == 0.0
    assert result["status"] == "needs_review"


async def test_empty_transcript_analysis_ends_in_needs_review_not_a_crash():
    outputs = default_outputs()
    outputs[RequirementsOutput] = RequirementsOutput(requirements=[])
    deps, _ = make_deps(outputs, {})
    _, result = await _run(deps)
    assert result["components"] == []
    assert result["status"] == "needs_review"
    assert result["validation"]["issues"][0]["code"] == "no_components"
    assert "No requirements were extracted from the transcript." in result["errors"]


async def test_missing_structured_output_raises_a_graph_error():
    deps, _ = make_deps({}, {})
    with pytest.raises(GraphError):
        await extract_requirements({"transcript": TRANSCRIPT}, deps)


async def test_requirements_are_sent_numbered_to_the_classifier():
    deps, client = make_deps(default_outputs(), {})
    await classify_components({"requirements": ["Order API", "SAP integration"]}, deps)
    assert client.responses.calls[0]["input"] == "1. Order API\n2. SAP integration"
    assert client.responses.calls[0]["reasoning"] == {"effort": "low"}


async def test_candidates_are_shown_to_the_selector_with_their_positions():
    deps, client = make_deps(default_outputs(), {})
    state = {
        "components": [{"name": "Core API", "category": "backend", "search_query": "orders api"}],
        "budget_matches": [
            {"component": "Core API", "reference_budget_id": "BUD-1", "hours": 100.0, "rank": 1, "summary": "Orders API: x"}
        ],
    }
    await generate_estimate(state, deps)
    sent = client.responses.calls[0]["input"]
    assert "## Component: Core API\nCategory: backend" in sent
    assert "1. Orders API: x [budget BUD-1, 100 h]" in sent
    # The model is told not to propose hours, and its output has no field for them.
    assert "Do not compute or propose hours" in client.responses.calls[0]["instructions"]
    assert not any("hour" in field for field in SelectionOutput.model_fields)


async def test_total_is_recomputed_from_the_components():
    deps, _ = make_deps(default_outputs(), {})
    state = {
        "estimate": {
            "components": [
                {"name": "A", "category": "backend", "hours": 115.0, "reference_hours": [100.0], "has_references": True},
                {"name": "B", "category": "backend", "hours": 57.5, "reference_hours": [50.0], "has_references": True},
            ],
            "total_hours": 999.0,
        }
    }
    update = await validate_and_consolidate(state, deps)
    assert update["estimate"]["total_hours"] == 172.5
    assert update["validation"]["valid"] is True


async def test_routing_and_terminal_nodes_set_the_status():
    assert route_after_validation({"validation": {"valid": True}}) == "mark_validated"
    assert route_after_validation({"validation": {"valid": False}}) == "mark_needs_review"
    assert route_after_validation({}) == "mark_needs_review"
    assert await mark_validated({}) == {"status": "validated"}
    assert await mark_needs_review({"validation": {"issues": [1]}}) == {"status": "needs_review"}


async def test_checkpointer_keeps_each_thread_separate():
    deps, _ = make_deps(default_outputs(), {"orders api": CORE_CHUNKS})
    saver = InMemorySaver()
    graph = build_graph(saver, deps)
    await graph.ainvoke({"transcript": TRANSCRIPT}, {"configurable": {"thread_id": "a"}})
    await graph.ainvoke({"transcript": "Another transcript, also long enough to be valid input."}, {"configurable": {"thread_id": "b"}})
    state_a = await graph.aget_state({"configurable": {"thread_id": "a"}})
    state_b = await graph.aget_state({"configurable": {"thread_id": "b"}})
    assert state_a.values["transcript"] == TRANSCRIPT
    assert state_b.values["transcript"].startswith("Another")
    # The accumulator of one thread is not polluted by the other.
    assert len(state_a.values["budget_matches"]) == len(state_b.values["budget_matches"])
    assert state_a.next == ()


async def test_selection_names_are_matched_leniently():
    outputs = default_outputs()
    outputs[SelectionOutput].selections[0].component = "  core   api "
    deps, _ = make_deps(outputs, {"orders api": CORE_CHUNKS})
    _, result = await _run(deps)
    assert result["estimate"]["components"][0]["hours"] == pytest.approx(172.5)
    assert result["errors"] == []
