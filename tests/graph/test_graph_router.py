import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from openai import APIError

from app.graph.build import build_graph
from app.graph.runtime import get_graph_runtime
from app.main import app
from tests.graph.fakes import CORE_CHUNKS, default_outputs, make_deps

URL = "/estimate/graph"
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
    app.dependency_overrides.pop(get_graph_runtime, None)


def _use(runtime: _Runtime) -> None:
    app.dependency_overrides[get_graph_runtime] = lambda: runtime


def _graph():
    deps, _ = make_deps(default_outputs(), {"orders api": CORE_CHUNKS})
    return build_graph(InMemorySaver(), deps)


def test_post_returns_the_structured_estimate_with_its_status(client):
    _use(_Runtime(_graph()))
    response = client.post(URL, json=BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_review"
    assert body["estimate"]["total_hours"] == 172.5
    assert body["estimate"]["components"][0]["name"] == "Core API"
    assert body["requirements"] == ["Order API", "SAP integration"]
    assert body["estimation_id"]


def test_every_execution_gets_its_own_estimation_id(client):
    _use(_Runtime(_graph()))
    first = client.post(URL, json=BODY).json()["estimation_id"]
    second = client.post(URL, json=BODY).json()["estimation_id"]
    assert first != second


def test_checkpointed_state_can_be_read_back_by_id(client):
    _use(_Runtime(_graph()))
    estimation_id = client.post(URL, json=BODY).json()["estimation_id"]
    response = client.get(f"{URL}/{estimation_id}")
    assert response.status_code == 200
    assert response.json()["values"]["status"] == "needs_review"
    assert response.json()["next_nodes"] == []


def test_unknown_estimation_id_is_404(client):
    _use(_Runtime(_graph()))
    assert client.get(f"{URL}/does-not-exist").status_code == 404


def test_short_transcript_is_rejected_before_running(client):
    _use(_Runtime(_graph()))
    assert client.post(URL, json={"transcript": "too short"}).status_code == 422


def test_missing_configuration_is_a_500_without_details(client):
    _use(_Runtime(error=RuntimeError("OPENAI_API_KEY is not configured.")))
    response = client.post(URL, json=BODY)
    assert response.status_code == 500
    assert "OPENAI_API_KEY" not in response.text


def test_upstream_openai_failure_is_a_502(client):
    class Boom:
        async def ainvoke(self, *_a, **_k):
            raise APIError("boom", httpx.Request("POST", "https://x"), body=None)

    _use(_Runtime(Boom()))
    assert client.post(URL, json=BODY).status_code == 502
