"""Métricas por petición: lo que se mide, que sea verdad y que no filtre contenido."""

import json
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.config import settings
from app.metrics_store import percentile, read_events, summarize
from app.observability import RequestMetricsMiddleware, record_llm_usage, tracked_endpoint


def _app(handler_status: int = 200, tokens=(100, 40), cost=0.002, cached=False) -> TestClient:
    mini = FastAPI()
    mini.add_middleware(RequestMetricsMiddleware)

    @mini.post("/estimate/grounded")
    def estimate(payload: dict):
        record_llm_usage(prompt_tokens=tokens[0], completion_tokens=tokens[1], cost_usd=cost, cached=cached)
        if handler_status != 200:
            raise HTTPException(status_code=handler_status, detail="x")
        return {"ok": True}

    @mini.get("/health")
    def health():
        return {"status": "ok"}

    @mini.post("/estimate/graph")
    def boom(payload: dict):
        raise RuntimeError("fallo inesperado")

    return TestClient(mini, raise_server_exceptions=False)


def test_records_latency_tokens_cost_and_status():
    _app().post("/estimate/grounded", json={"query": "texto secreto del cliente"})
    (event,) = read_events()
    assert event["endpoint"] == "/estimate/grounded"
    assert event["status"] == 200
    assert event["prompt_tokens"] == 100 and event["completion_tokens"] == 40
    assert event["estimated_cost_usd"] == pytest.approx(0.002)
    assert event["latency_ms"] >= 0
    assert event["llm_calls"] == 1


def test_event_contains_no_request_content():
    _app().post("/estimate/grounded", json={"query": "texto secreto del cliente"})
    assert "secreto" not in Path(settings.metrics_log_path).read_text()


def test_error_status_is_recorded():
    _app(handler_status=502).post("/estimate/grounded", json={})
    assert read_events()[0]["status"] == 502


def test_unhandled_exception_counts_as_500():
    _app().post("/estimate/graph", json={})
    assert read_events()[0]["status"] == 500


def test_cache_hit_costs_nothing_and_is_counted_apart():
    _app(cached=True).post("/estimate/grounded", json={})
    (event,) = read_events()
    assert event["estimated_cost_usd"] == 0 and event["prompt_tokens"] == 0
    assert event["cache_hits"] == 1 and event["llm_calls"] == 0


def test_health_and_untracked_routes_are_not_recorded():
    client = _app()
    client.get("/health")
    assert read_events() == []


def test_usage_outside_a_request_is_ignored():
    record_llm_usage(prompt_tokens=5, completion_tokens=5, cost_usd=1.0, cached=False)  # no debe lanzar


def test_unwritable_log_never_breaks_the_response(monkeypatch):
    monkeypatch.setattr("app.config.settings.metrics_log_path", "/proc/no-se-puede/requests.jsonl")
    assert _app().post("/estimate/grounded", json={}).status_code == 200


def test_session_ids_are_grouped_into_one_endpoint():
    assert tracked_endpoint("POST", "/api/v1/sessions/abc-123/estimate") == "/api/v1/sessions/{id}/estimate"
    assert tracked_endpoint("GET", "/api/v1/sessions/abc-123/estimate") is None
    assert tracked_endpoint("POST", "/embeddings/ingest") is None


def test_percentile_is_nearest_rank():
    assert percentile([], 95) is None
    assert percentile(list(range(1, 21)), 95) == 19
    assert percentile([7.0], 95) == 7.0


def _event(latency, status=200, cost=0.01, endpoint="/e"):
    return {"timestamp": "2026-01-01T00:00:00+00:00", "endpoint": endpoint, "status": status, "latency_ms": latency,
            "prompt_tokens": 10, "completion_tokens": 5, "estimated_cost_usd": cost}


def test_summary_signals():
    events = [_event(100), _event(200), _event(300), _event(4000, status=502, cost=0.0)]
    s = summarize(events)
    assert s["requests"] == 4 and s["errors"] == 1 and s["error_rate"] == 0.25
    assert s["latency_ms"]["mean"] == 1150 and s["latency_ms"]["p95"] == 4000
    assert s["cost_usd"]["total"] == pytest.approx(0.03)
    assert s["cost_usd"]["mean_per_request"] == pytest.approx(0.0075)


def test_summary_of_nothing_is_not_a_crash():
    assert summarize([])["requests"] == 0


def test_summary_endpoint_is_protected_and_reads_the_log(monkeypatch):
    from app.main import app

    client = TestClient(app)
    monkeypatch.setattr("app.config.settings.ai_service_token", "t-123")
    assert client.get("/metrics/summary").status_code == 401
    body = client.get("/metrics/summary", headers={"X-Service-Token": "t-123"}).json()
    assert body["requests"] == 0


def test_malformed_line_is_skipped():
    path = Path(settings.metrics_log_path)
    path.write_text(json.dumps(_event(10)) + "\n{cortada\n")
    assert len(read_events()) == 1


# --- de extremo a extremo: el contador lo alimenta de verdad llm_service ----------------
async def test_llm_service_feeds_the_request_counter():
    """Las pruebas de arriba llaman a `record_llm_usage` a mano. Esta comprueba el
    cableado real: una llamada estructurada al modelo (simulado) dentro de una
    petición rastreada deja tokens y coste en el evento."""
    from unittest.mock import AsyncMock, patch

    import instructor
    import litellm
    import httpx

    import app.services.llm_service as svc
    from app.schemas import EstimationResult
    from tests.test_llm_service import _estimation_result_json

    svc._instructor_client = None
    mini = FastAPI()
    mini.add_middleware(RequestMetricsMiddleware)

    @mini.post("/estimate/grounded")
    async def estimate(payload: dict):
        await svc.generate_structured("s", "u", EstimationResult)
        return {"ok": True}

    async def fake_acompletion(self, *args, **kwargs):
        return litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            mock_response=_estimation_result_json(),
        )

    def json_mode_client():
        return instructor.from_litellm(svc._get_router().acompletion, mode=instructor.Mode.JSON)

    with (
        patch.object(svc._cache, "get", AsyncMock(return_value=None)),
        patch.object(svc._cache, "set", AsyncMock()),
        patch.object(svc, "_get_instructor_client", side_effect=json_mode_client),
        patch.object(svc.Router, "acompletion", new=fake_acompletion),
    ):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mini), base_url="http://t") as client:
            response = await client.post("/estimate/grounded", json={})

    svc._instructor_client = None
    assert response.status_code == 200
    (event,) = read_events()
    assert event["llm_calls"] == 1
    assert event["prompt_tokens"] > 0 and event["completion_tokens"] > 0


def test_cost_is_derived_from_tokens_not_from_the_provider_figure():
    from app.observability import cost_from_tokens

    # gpt-4o-mini: 0,15 USD / 1M tokens de entrada, 0,60 USD / 1M de salida
    cost = cost_from_tokens("gpt-4o-mini", 29_920, 2_486, fallback=0.000786)
    assert cost == pytest.approx(29_920 * 0.15e-6 + 2_486 * 0.60e-6, rel=0.05)


def test_unknown_model_falls_back_to_the_provider_cost_then_to_zero():
    from app.observability import cost_from_tokens

    assert cost_from_tokens("modelo-que-no-existe", 100, 10, fallback=0.5) == 0.5
    assert cost_from_tokens("modelo-que-no-existe", 100, 10, fallback=None) == 0.0
