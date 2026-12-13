from langgraph.checkpoint.memory import InMemorySaver

from app.multiagent.build import build_agent_graph
from app.multiagent.schemas import SupervisorDecision
from app.multiagent.supervisor import LADDER, fallback_next, is_legal
from tests.multiagent.fakes import LADDER_SCRIPT, make_agent_deps

TRANSCRIPT = "A discovery meeting transcript, long enough to be a realistic input for the agents."


async def _run(deps, thread="t"):
    graph = build_agent_graph(InMemorySaver(), deps)
    await graph.ainvoke({"transcript": TRANSCRIPT, "estimation_id": thread}, {"configurable": {"thread_id": thread}})
    return graph, (await graph.aget_state({"configurable": {"thread_id": thread}})).values


async def test_routing_follows_the_model_and_leaves_one_row_per_decision():
    deps, client = make_agent_deps()
    _, values = await _run(deps)
    history = values["routing_history"]
    assert [row["next_agent"] for row in history] == [*LADDER, "finish"]
    assert {row["source"] for row in history} == {"llm"}
    assert [row["step"] for row in history] == [0, 1, 2, 3, 4]
    assert all(row["reason"] for row in history)
    assert client.router_calls() == 5


async def test_an_illegal_proposal_is_overridden_by_the_ladder():
    # The model asks for the search before anything was extracted.
    script = [SupervisorDecision(next_agent="budget_searcher", reason="skip ahead"), *LADDER_SCRIPT[1:]]
    deps, _ = make_agent_deps(script=script)
    _, values = await _run(deps)
    first = values["routing_history"][0]
    assert first["next_agent"] == "requirements_extractor"
    assert first["source"] == "fallback"
    assert "not legal" in first["reason"]


async def test_an_agent_is_never_dispatched_twice():
    script = [LADDER_SCRIPT[0], LADDER_SCRIPT[0], *LADDER_SCRIPT[1:]]
    deps, _ = make_agent_deps(script=script)
    _, values = await _run(deps)
    dispatched = [row["next_agent"] for row in values["routing_history"]]
    assert dispatched.count("requirements_extractor") == 1
    assert values["routing_history"][1]["source"] == "fallback"


async def test_a_failing_router_falls_back_to_the_ladder_and_the_run_finishes():
    deps, _ = make_agent_deps(script=[RuntimeError("model down")] * 5)
    _, values = await _run(deps)
    history = values["routing_history"]
    assert [row["next_agent"] for row in history] == [*LADDER, "finish"]
    assert {row["source"] for row in history} == {"fallback"}
    assert values["estimate"]["components"]


async def test_the_step_budget_ends_the_run():
    deps, _ = make_agent_deps(max_steps=2)
    _, values = await _run(deps)
    history = values["routing_history"]
    assert [row["source"] for row in history] == ["llm", "llm", "limit"]
    assert history[-1]["next_agent"] == "finish"
    assert values.get("estimate") is None


async def test_rules_router_makes_no_model_call():
    deps, client = make_agent_deps(router="rules")
    _, values = await _run(deps)
    assert client.router_calls() == 0
    assert {row["source"] for row in values["routing_history"]} == {"rules"}
    assert [row["next_agent"] for row in values["routing_history"]] == [*LADDER, "finish"]


def test_a_search_without_results_still_lets_the_estimate_be_generated():
    state = {
        "transcript": "t",
        "components": [{"name": "A", "category": "backend", "search_query": "q"}],
        "budget_matches": [],
        "routing_history": [
            {"step": 0, "next_agent": "requirements_extractor"},
            {"step": 1, "next_agent": "budget_searcher"},
        ],
    }
    assert is_legal("estimate_generator", state)
    assert not is_legal("budget_searcher", state)
    assert fallback_next(state) == "estimate_generator"


def test_finish_is_always_legal_and_unknown_targets_are_not():
    assert is_legal("finish", {})
    assert not is_legal("human_review_gate", {"transcript": "t"})
