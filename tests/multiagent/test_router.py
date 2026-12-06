import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from openai import APIError

from app.main import app
from app.multiagent.build import build_agent_graph
from app.multiagent.runtime import get_agent_runtime
from tests.multiagent.fakes import make_agent_deps, ungrounded_outputs

URL = "/estimate/agents"
BODY = {"transcript": "A discovery meeting transcript that is comfortably longer than fifty characters."}


class _Runtime:
    def __init__(self, graph=None, error: Exception | None = None) -> None:
        self._graph, self._error = graph, error

    async def graph(self):
        if self._error:
            raise self._error
        return self._graph


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.pop(get_agent_runtime, None)


def _use(runtime) -> None:
    app.dependency_overrides[get_agent_runtime] = lambda: runtime


def _paused_graph():
    deps, _ = make_agent_deps(ungrounded_outputs())
    return build_agent_graph(InMemorySaver(), deps)


def test_a_reliable_run_returns_the_final_estimate(client):
    deps, _ = make_agent_deps()
    _use(_Runtime(build_agent_graph(InMemorySaver(), deps)))
    body = client.post(URL, json=BODY).json()
    assert body["state"] == "completed" and body["status"] == "validated"
    assert body["pending_review"] is None
    assert [r["next_agent"] for r in body["routing_history"]][-1] == "finish"


def test_an_unreliable_run_answers_awaiting_human_review(client):
    _use(_Runtime(_paused_graph()))
    body = client.post(URL, json=BODY).json()
    assert body["state"] == "paused" and body["status"] == "awaiting_human_review"
    assert body["pending_review"]["confidence"] == 0.4 and body["pending_review"]["reasons"]
    assert body["estimate"]["total_hours"] == 172.5


def test_resume_applies_the_decision_and_finishes(client):
    _use(_Runtime(_paused_graph()))
    estimation_id = client.post(URL, json=BODY).json()["estimation_id"]
    body = client.post(
        f"{URL}/{estimation_id}/resume",
        json={"decision": "adjust", "component_hours": {"SAP sync": 100}, "note": "from the vendor quote"},
    ).json()
    assert body["state"] == "completed" and body["status"] == "validated"
    assert body["estimate"]["total_hours"] == 272.5
    assert body["human_decision"]["decision"] == "adjust"
    assert body["agent_contributions"][-1]["agent"] == "human"


def test_a_paused_run_can_be_read_back_later(client):
    _use(_Runtime(_paused_graph()))
    estimation_id = client.post(URL, json=BODY).json()["estimation_id"]
    body = client.get(f"{URL}/{estimation_id}").json()
    assert body["status"] == "awaiting_human_review" and body["pending_review"]["reasons"]


def test_resume_of_a_completed_run_is_a_conflict(client):
    deps, _ = make_agent_deps()
    _use(_Runtime(build_agent_graph(InMemorySaver(), deps)))
    estimation_id = client.post(URL, json=BODY).json()["estimation_id"]
    assert client.post(f"{URL}/{estimation_id}/resume", json={"decision": "approve"}).status_code == 409


def test_unknown_ids_are_not_found(client):
    _use(_Runtime(_paused_graph()))
    assert client.get(f"{URL}/nope").status_code == 404
    assert client.post(f"{URL}/nope/resume", json={"decision": "approve"}).status_code == 404


def test_an_invalid_decision_is_rejected_before_reaching_the_graph(client):
    _use(_Runtime(_paused_graph()))
    assert client.post(f"{URL}/x/resume", json={"decision": "maybe"}).status_code == 422
    assert client.post(URL, json={"transcript": "short"}).status_code == 422


def test_a_provider_failure_is_a_502(client):
    deps, fake = make_agent_deps()

    async def boom(**_kwargs):
        raise APIError("down", httpx.Request("POST", "https://x"), body=None)

    fake.responses.parse = boom
    _use(_Runtime(build_agent_graph(InMemorySaver(), deps)))
    assert client.post(URL, json=BODY).status_code == 502


def test_a_missing_configuration_is_a_500(client):
    _use(_Runtime(error=RuntimeError("OPENAI_API_KEY is not configured.")))
    assert client.post(URL, json=BODY).status_code == 500
