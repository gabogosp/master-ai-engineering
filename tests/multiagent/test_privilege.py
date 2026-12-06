import pytest
import structlog
from structlog.testing import capture_logs

from app.agent.schemas import CalculateEstimateArgs, ComponentReferences, SearchBudgetsArgs
from app.multiagent.deps import build_tool_registry
from app.multiagent.privilege import (
    AGENT_PRIVILEGES,
    CALCULATE_ESTIMATE,
    SEARCH_BUDGETS,
    VALIDATE_ESTIMATE,
    PrivilegeViolation,
    allowed_tools,
    guarded_call,
)
from tests.graph.fakes import fake_session, retrieval
from tests.multiagent.fakes import BY_QUERY

SEARCH = SearchBudgetsArgs(query="orders api")
CALC = CalculateEstimateArgs(components=[ComponentReferences(name="A", reference_amounts=[100.0])])


def _registry(calls: list[str] | None = None):
    registry = build_tool_registry(fake_session, lambda _t: [0.1], retrieval(BY_QUERY, calls))
    return registry


def test_each_agent_declares_only_its_own_tools():
    assert AGENT_PRIVILEGES["supervisor"] == frozenset()
    assert AGENT_PRIVILEGES["requirements_extractor"] == frozenset()
    assert AGENT_PRIVILEGES["budget_searcher"] == {SEARCH_BUDGETS}
    assert AGENT_PRIVILEGES["estimate_generator"] == {CALCULATE_ESTIMATE}
    assert AGENT_PRIVILEGES["coherence_validator"] == {VALIDATE_ESTIMATE}
    assert allowed_tools("someone_else") == frozenset()


async def test_an_allowed_call_runs_and_is_audited():
    calls: list[str] = []
    with capture_logs() as logs:
        result, row = await guarded_call(
            "budget_searcher", SEARCH_BUDGETS, SEARCH, registry=_registry(calls), step=1, estimation_id="e1"
        )
    assert calls == ["orders api"] and result["count"] == 2
    assert row["outcome"] == "ok" and row["tool"] == SEARCH_BUDGETS and row["step"] == 1
    event = next(entry for entry in logs if entry["event"] == "agent_action")
    assert event["agent"] == "budget_searcher" and event["estimation_id"] == "e1"
    assert event["args_digest"] == row["args_digest"]


async def test_a_denied_call_never_reaches_the_tool_and_is_recorded():
    calls: list[str] = []
    with capture_logs() as logs:
        result, row = await guarded_call(
            "estimate_generator", SEARCH_BUDGETS, SEARCH, registry=_registry(calls), step=2, estimation_id="e1"
        )
    assert calls == []
    assert result["error"] == "privilege_denied"
    assert row["outcome"] == "denied" and row["agent"] == "estimate_generator"
    assert any(entry["event"] == "agent_privilege_denied" and entry["log_level"] == "error" for entry in logs)


async def test_the_tool_free_agents_cannot_call_any_tool():
    for agent in ("requirements_extractor", "supervisor"):
        for tool, args in ((SEARCH_BUDGETS, SEARCH), (CALCULATE_ESTIMATE, CALC)):
            result, row = await guarded_call(agent, tool, args, registry=_registry(), step=0, estimation_id=None)
            assert result["error"] == "privilege_denied" and row["outcome"] == "denied"


async def test_strict_mode_raises_instead_of_returning():
    with pytest.raises(PrivilegeViolation) as raised:
        await guarded_call(
            "coherence_validator", CALCULATE_ESTIMATE, CALC, registry=_registry(), step=0, estimation_id=None, strict=True
        )
    assert raised.value.agent == "coherence_validator" and raised.value.tool == CALCULATE_ESTIMATE


async def test_a_failing_tool_is_reported_without_raising():
    async def broken(_args):
        raise TimeoutError("db down")

    result, row = await guarded_call(
        "budget_searcher", SEARCH_BUDGETS, SEARCH, registry={SEARCH_BUDGETS: broken}, step=0, estimation_id=None
    )
    assert result["error"] == "TimeoutError" and row["outcome"] == "error"


async def test_the_digest_identifies_the_arguments():
    registry = _registry()
    _, first = await guarded_call("budget_searcher", SEARCH_BUDGETS, SEARCH, registry=registry, step=0, estimation_id=None)
    _, again = await guarded_call("budget_searcher", SEARCH_BUDGETS, SEARCH, registry=registry, step=0, estimation_id=None)
    _, other = await guarded_call(
        "budget_searcher", SEARCH_BUDGETS, SearchBudgetsArgs(query="sap integration"), registry=registry, step=0, estimation_id=None
    )
    assert first["args_digest"] == again["args_digest"] != other["args_digest"]
