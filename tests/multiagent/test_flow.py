import logfire
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.observability import SpanTreeRecorder, configure_observability
from app.multiagent.build import build_agent_graph
from app.multiagent.runtime import build_response, thread_config
from app.multiagent.schemas import ReviewDecision
from app.multiagent.state import privilege_violations
from tests.multiagent.fakes import make_agent_deps, ungrounded_outputs

TRANSCRIPT = "A discovery meeting transcript, long enough to be a realistic input for the agents."
CONFIG = thread_config("e1")


async def _start(deps, saver=None):
    graph = build_agent_graph(saver or InMemorySaver(), deps)
    await graph.ainvoke({"transcript": TRANSCRIPT, "estimation_id": "e1"}, CONFIG)
    return graph


async def _resume(graph, **decision):
    from langgraph.types import Command

    await graph.ainvoke(Command(resume=ReviewDecision(**decision).model_dump()), CONFIG)
    return await graph.aget_state(CONFIG)


async def test_a_reliable_estimate_completes_without_pausing():
    deps, _ = make_agent_deps()
    graph = await _start(deps)
    snapshot = await graph.aget_state(CONFIG)
    assert snapshot.next == () and snapshot.interrupts == ()
    response = build_response("e1", snapshot)
    assert response.state == "completed" and response.status == "validated"
    assert response.confidence == 1.0 and response.pending_review is None
    # median(100, 200) * 1.15 and the single SAP reference.
    assert response.estimate["total_hours"] == pytest.approx(172.5 + 345.0)


async def test_an_unreliable_estimate_pauses_and_the_pause_is_persisted():
    deps, _ = make_agent_deps(ungrounded_outputs())
    graph = await _start(deps)
    snapshot = await graph.aget_state(CONFIG)
    assert snapshot.next == ("human_review_gate",)
    response = build_response("e1", snapshot)
    assert response.state == "paused" and response.status == "awaiting_human_review"
    assert response.pending_review.confidence == 0.4
    assert "0.40 is below the 0.60 threshold" in response.pending_review.reasons[0]
    assert response.pending_review.estimate["total_hours"] == pytest.approx(172.5)
    # The pause is not a stored status: it is derived from the checkpoint.
    assert snapshot.values.get("status") is None


async def test_resume_continues_from_the_checkpoint_with_a_new_graph_instance():
    saver = InMemorySaver()
    deps, _ = make_agent_deps(ungrounded_outputs())
    await _start(deps, saver)
    # A different compiled graph over the same checkpointer, as another process would have.
    other, _ = make_agent_deps(ungrounded_outputs())
    graph = build_agent_graph(saver, other)
    snapshot = await _resume(graph, decision="approve", note="reviewed")
    assert snapshot.next == () and snapshot.values["status"] == "validated"
    assert snapshot.values["human_decision"]["note"] == "reviewed"


async def test_resuming_does_not_duplicate_the_audit_trail_or_the_routing():
    deps, _ = make_agent_deps(ungrounded_outputs())
    graph = await _start(deps)
    before = (await graph.aget_state(CONFIG)).values
    after = (await _resume(graph, decision="approve")).values
    rows = after["agent_contributions"]
    keys = [(r["step"], r["agent"], r["action"], r["args_digest"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert rows[:-1] == before["agent_contributions"]
    assert rows[-1]["agent"] == "human" and rows[-1]["action"] == "review_decision"
    assert after["routing_history"] == before["routing_history"]


async def test_adjust_folds_the_reviewers_hours_into_the_estimate():
    deps, _ = make_agent_deps(ungrounded_outputs())
    graph = await _start(deps)
    snapshot = await _resume(graph, decision="adjust", component_hours={"SAP sync": 120})
    estimate = snapshot.values["estimate"]
    assert snapshot.values["status"] == "validated"
    assert estimate["components"][1]["hours"] == 120.0
    assert estimate["total_hours"] == pytest.approx(172.5 + 120.0)


async def test_reject_ends_the_run_as_rejected():
    deps, _ = make_agent_deps(ungrounded_outputs())
    graph = await _start(deps)
    response = build_response("e1", await _resume(graph, decision="reject", note="out of scope"))
    assert response.status == "rejected" and response.state == "completed"
    assert response.human_decision["note"] == "out of scope"


async def test_the_extractor_uses_no_tool_and_every_tool_call_is_audited():
    deps, _ = make_agent_deps()
    graph = await _start(deps)
    values = (await graph.aget_state(CONFIG)).values
    rows = values["agent_contributions"]
    assert all(r["tool"] is None for r in rows if r["agent"] == "requirements_extractor")
    tools_by_agent = {}
    for row in rows:
        if row["tool"]:
            tools_by_agent.setdefault(row["agent"], set()).add(row["tool"])
    assert tools_by_agent == {
        "budget_searcher": {"search_budgets"},
        "estimate_generator": {"calculate_estimate"},
        "coherence_validator": {"validate_estimate"},
    }
    # One search per component, each with its own row.
    assert sum(1 for r in rows if r["action"] == "tool:search_budgets") == 2
    assert privilege_violations(values) == []


async def test_the_routing_decisions_appear_in_the_trace():
    recorder = SpanTreeRecorder()
    configure_observability(recorder=recorder)
    deps, _ = make_agent_deps(ungrounded_outputs())
    graph = build_agent_graph(InMemorySaver(), deps)
    with logfire.span("multi-agent run {estimation_id}", estimation_id="e1"):
        await graph.ainvoke({"transcript": TRANSCRIPT, "estimation_id": "e1"}, CONFIG)
    tree = recorder.render()
    assert tree.count("supervisor: route") == 5
    assert "next_agent=budget_searcher" in tree and "source=llm" in tree
    assert "agent: coherence_validator" in tree
