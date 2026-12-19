from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "streamlit_app.py")

FAKE_RESULT = {
    "summary": "Resumen de prueba para el sistema de tickets.",
    "confidence_pct": 80,
    "phases": [
        {
            "name": "Implementación",
            "duration_weeks": 4,
            "cost_eur": 10_000,
            "summary": "Desarrollo del backend y frontend principal del proyecto.",
        }
    ],
    "total_duration_weeks": 4,
    "total_cost_eur": 10_000,
}

FAKE_RESPONSE_BODY = {
    "result": FAKE_RESULT,
    "prompt_version": "v1",
    "model": "gpt-4o-mini-mock",
    "provider": "openai",
    "input_tokens": 111,
    "output_tokens": 22,
    "created_at": "2026-09-27T00:00:00Z",
}

EMPTY_METRICS_SUMMARY = {"requests": 0, "errors": 0, "error_rate": None, "latency_ms": None, "cost_usd": None,
                         "tokens": {"input": 0, "output": 0}, "by_endpoint": [], "recent": []}

FAKE_SESSION_ID = "11111111-1111-1111-1111-111111111111"

FAKE_SESSION_RESPONSE_BODY = {
    **FAKE_RESPONSE_BODY,
    "project_metadata": {
        "project_name": "Turnos VetCare",
        "assumed_team_size": 2,
        "mentioned_technologies": ["FastAPI"],
        "agreed_scope": None,
    },
    "history_turns": 1,
}


def _fake_handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/api/v1/sessions":
        return httpx.Response(200, json={"session_id": FAKE_SESSION_ID})
    if path == "/api/v1/estimate":
        return httpx.Response(200, json=FAKE_RESPONSE_BODY)
    if path == f"/api/v1/sessions/{FAKE_SESSION_ID}/estimate":
        return httpx.Response(200, json=FAKE_SESSION_RESPONSE_BODY)
    if path == "/metrics/summary":
        # El panel de monitorización lo pide en cada renderizado.
        return httpx.Response(200, json=EMPTY_METRICS_SUMMARY)
    raise AssertionError(f"Llamada inesperada a {path}")


_RealClient = httpx.Client


def _mock_httpx_client(*args, **kwargs):
    """Reemplaza httpx.Client por uno con un MockTransport: intercepta la
    llamada real por red y devuelve respuestas fijas para /sessions,
    /estimate y /sessions/{id}/estimate, sin necesitar un servidor
    corriendo.

    Usa `_RealClient` (guardada antes del patch) para no recursar contra el
    propio mock.
    """
    return _RealClient(transport=httpx.MockTransport(_fake_handler))


def _find_button(at, label: str):
    return next(b for b in at.button if b.label == label)


def test_streamlit_initial_render():
    """Verifica que el formulario (ya no el chat) renderice sus elementos
    iniciales, incluida la pestaña de conversación (que crea una sesión al
    cargar la página)."""
    with patch("httpx.Client", side_effect=_mock_httpx_client):
        at = AppTest.from_file(APP_PATH).run()

        assert not at.exception
        assert at.title[0].value == "📋 Estimador de Proyectos"
        # quick estimate + grounded estimate + agent + graph + agents
        assert len(at.text_area) == 5
        # type, detail, format, prompt version + search mode (grounded)
        # + sample, model and effort (agent) + sample (graph) + sample (agents)
        # + monitor window
        assert len(at.selectbox) == 11
        assert len(at.sidebar) > 0
        assert at.session_state["session_id"] == FAKE_SESSION_ID


def test_streamlit_sends_the_service_token(monkeypatch):
    """Toda llamada de Streamlit al servicio IA lleva X-Service-Token cuando hay
    token configurado; si no, el servicio respondería 401 a la interfaz."""
    monkeypatch.setattr("app.config.settings.ai_service_token", "token-de-prueba")
    seen: list[str | None] = []

    def factory(*args, **kwargs):
        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.headers.get("x-service-token"))
            return _fake_handler(request)

        return _RealClient(transport=httpx.MockTransport(handler), headers=kwargs.get("headers"))

    with patch("httpx.Client", side_effect=factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area[0].set_value(
            "El cliente necesita un sistema de tickets de soporte con estados y comentarios internos."
        )
        _find_button(at, "Generar estimación").click().run()

    assert not at.exception
    assert len(seen) >= 2, "la carga de la página y el envío del formulario son dos llamadas"
    assert set(seen) == {"token-de-prueba"}


def test_streamlit_form_submission_shows_full_response():
    """Simula completar el formulario y enviarlo: la respuesta llega de una
    sola vez (bloqueante, estructurada) y las métricas quedan en
    session_state."""
    with patch("httpx.Client", side_effect=_mock_httpx_client):
        at = AppTest.from_file(APP_PATH).run()

        at.text_area[0].set_value(
            "El cliente necesita un sistema de tickets de soporte con estados y comentarios internos."
        )
        _find_button(at, "Generar estimación").click().run()

        assert not at.exception

        full_text = "\n".join(md.value for md in at.markdown)
        assert FAKE_RESULT["summary"] in full_text
        assert "Implementación" in full_text

        metrics = at.session_state["last_metrics"]
        assert metrics["model"] == "gpt-4o-mini-mock"
        assert metrics["provider"] == "openai"
        assert metrics["prompt_version"] == "v1"
        assert metrics["input_tokens"] == 111
        assert metrics["output_tokens"] == 22
        assert "elapsed_time" in metrics


def test_streamlit_form_rejects_short_description():
    """El formulario debe validar la longitud mínima antes de llamar al
    backend (no se llega a pegarle a /api/v1/estimate)."""
    with patch("httpx.Client", side_effect=_mock_httpx_client):
        at = AppTest.from_file(APP_PATH).run()

        at.text_area[0].set_value("Muy corto")
        _find_button(at, "Generar estimación").click().run()

        assert not at.exception
        assert any("al menos 20 caracteres" in e.value for e in at.error)
        assert "last_metrics" not in at.session_state


def test_streamlit_conversation_turn_updates_metadata():
    """Simula un turno en la pestaña de conversación: la sesión ya se creó
    al cargar la página, el turno llega como chat_input, y el
    project_metadata + history_turns devueltos quedan en session_state."""
    with patch("httpx.Client", side_effect=_mock_httpx_client):
        at = AppTest.from_file(APP_PATH).run()

        at.chat_input[0].set_value(
            "El cliente es una clínica veterinaria y quiere un sistema de turnos."
        ).run()

        assert not at.exception

        messages = at.session_state["conversation_messages"]
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert FAKE_RESULT["summary"] in messages[1]["content"]

        metadata = at.session_state["session_metadata"]
        assert metadata["project_name"] == "Turnos VetCare"
        assert metadata["mentioned_technologies"] == ["FastAPI"]
        assert at.session_state["session_history_turns"] == 1

        # La sidebar de Observabilidad es compartida entre pestañas: un
        # turno de conversación también debe actualizar last_metrics.
        last_metrics = at.session_state["last_metrics"]
        assert last_metrics["model"] == "gpt-4o-mini-mock"
        assert last_metrics["provider"] == "openai"
        assert last_metrics["input_tokens"] == 111
        assert last_metrics["output_tokens"] == 22
        assert "elapsed_time" in last_metrics


# --- Pestaña "Estimación con fuentes" -------------------------------------

GROUNDED_BUTTON = "Generar estimación con fuentes"
GROUNDED_QUERY = "Real-time payment gateway with fraud detection and settlement reconciliation"

_CHUNK_9 = (
    "[Project: Real-time payments gateway]\n\nComponent: Payment gateway core\n"
    "Description: High-throughput authorization service.\nEstimated hours: 220"
)
_CHUNK_10 = "Component: Real-time fraud detection\nEstimated hours: 200"


def _grounded_body(*, dangling=False, corrected=False, chunks=True) -> dict:
    cited_chunk = "999" if dangling else "9"
    gateway_status = "dangling_citation" if dangling else "grounded"
    return {
        "request_id": "req-ui-1",
        "estimate": {
            "summary": "La cobertura del contexto es buena para una pasarela de pagos.",
            "lines": [
                {
                    "component": "Payment gateway core",
                    "hours": 220.0,
                    "rationale": "Derivado de un presupuesto histórico similar.",
                    "grounded": True,
                    "sources": [
                        {
                            "chunk_id": cited_chunk,
                            "document_id": "BUD-2024-003",
                            "evidence": "Estimated hours: 220",
                        }
                    ],
                },
                {
                    "component": "Reporting",
                    "hours": 0.0,
                    "rationale": "Insufficient data: ningún fragmento cubre reportes.",
                    "grounded": False,
                    "sources": [],
                },
            ],
        },
        "citation_report": {
            "verdicts": [
                {
                    "component": "Payment gateway core",
                    "status": gateway_status,
                    "dangling_chunk_ids": [cited_chunk] if dangling else [],
                },
                {"component": "Reporting", "status": "insufficient_data", "dangling_chunk_ids": []},
            ]
        },
        "claimed_hours": 220.0,
        "verified_hours": 0.0 if dangling else 220.0,
        "corrected_after_dangling": corrected,
        "retrieved_chunks": (
            [
                {"chunk_id": "9", "document_id": "BUD-2024-003", "content": _CHUNK_9},
                {"chunk_id": "10", "document_id": "BUD-2024-003", "content": _CHUNK_10},
            ]
            if chunks
            else []
        ),
    }


class _GroundedBackend:
    """Backend simulado: delega todo lo demás al handler de siempre y
    registra cada llamada a /estimate/grounded."""

    def __init__(self, response: httpx.Response | Exception):
        self.response = response
        self.requests: list[dict] = []

    def _handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/estimate/grounded":
            return _fake_handler(request)
        import json

        self.requests.append(json.loads(request.content))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def factory(self, *args, **kwargs):
        return _RealClient(transport=httpx.MockTransport(self._handler))


def _run_grounded(backend: _GroundedBackend, *, query=GROUNDED_QUERY, configure=None):
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="grounded_query").set_value(query)
        if configure:
            configure(at)
        _find_button(at, GROUNDED_BUTTON).click().run()
        return at


def _ok(**kwargs) -> _GroundedBackend:
    return _GroundedBackend(httpx.Response(200, json=_grounded_body(**kwargs)))


def test_grounded_tab_is_present_alongside_the_other_tabs():
    with patch("httpx.Client", side_effect=_mock_httpx_client):
        at = AppTest.from_file(APP_PATH).run()

    assert [tab.label for tab in at.tabs] == [
        "⚡ Estimación rápida",
        "💬 Conversación",
        "🔎 Estimación con fuentes",
        "🤖 Agente de estimación",
        "🕸️ Grafo de estimación",
        "👥 Agentes y revisión humana",
        "📊 Monitor",
    ]


def test_grounded_tab_shows_summary_totals_and_one_row_per_component():
    at = _run_grounded(_ok())

    assert not at.exception and not at.error
    assert "La cobertura del contexto es buena" in "\n".join(m.value for m in at.markdown)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Horas verificadas"] == "220"
    assert metrics["✅ Fundamentada"] == "1"
    assert metrics["⚠️ Cita inválida"] == "0"
    assert metrics["➖ Sin datos suficientes"] == "1"
    rows = at.dataframe[0].value
    assert list(rows["Componente"]) == ["Payment gateway core", "Reporting"]
    assert list(rows["Horas"]) == [220.0, 0.0]
    assert "chunk 9 (BUD-2024-003)" in rows["Fuentes"][0]
    assert rows["Fuentes"][1] == "—"


def test_each_component_expander_shows_the_cited_evidence_next_to_the_real_chunk():
    at = _run_grounded(_ok())

    labels = [e.label for e in at.expander]
    assert "✅ Fundamentada · Payment gateway core · 220 h" in labels
    assert "➖ Sin datos suficientes · Reporting · 0 h" in labels
    detail = next(e for e in at.expander if e.label.startswith("✅"))
    text = "\n".join(m.value for m in detail.markdown)
    assert "Evidencia citada" in text and "Estimated hours: 220" in text
    assert _CHUNK_9 in [c.value for c in detail.code]


def test_retrieved_context_is_listed_with_every_chunk():
    at = _run_grounded(_ok())

    context = next(e for e in at.expander if e.label.startswith("📚 Contexto recuperado (2"))
    assert [c.value for c in context.code] == [_CHUNK_9, _CHUNK_10]


def test_request_id_is_shown_so_it_can_be_found_in_the_logs():
    at = _run_grounded(_ok())

    assert any("req-ui-1" in c.value for c in at.caption)


def test_a_dangling_citation_is_shown_as_an_error_and_marked_on_its_row():
    at = _run_grounded(_ok(dangling=True, corrected=True))

    assert any("no existen en el contexto recuperado" in e.value for e in at.error)
    assert any("no existe en el contexto recuperado" in e.value for e in at.error)
    assert any("solo 0 h tienen citas verificadas" in w.value for w in at.warning)
    assert any("se le pidió corregirla" in i.value for i in at.info)
    assert at.dataframe[0].value["Estado"][0] == "⚠️ Cita inválida"
    assert {m.label: m.value for m in at.metric}["⚠️ Cita inválida"] == "1"


def test_no_retrieved_chunks_shows_a_warning_instead_of_a_blank_result():
    body = _grounded_body(chunks=False)
    body["estimate"]["lines"] = []
    body["citation_report"]["verdicts"] = []
    body["claimed_hours"] = body["verified_hours"] = 0.0
    at = _run_grounded(_GroundedBackend(httpx.Response(200, json=body)))

    assert not at.exception
    assert any("No se recuperó ningún fragmento" in w.value for w in at.warning)


def test_default_request_is_hybrid_k5_without_rerank():
    backend = _ok()

    _run_grounded(backend)

    assert backend.requests == [
        {"query": GROUNDED_QUERY, "k": 5, "search_mode": "hybrid", "rerank": False}
    ]


def test_the_chosen_search_options_are_sent_to_the_backend():
    backend = _ok()

    def configure(at):
        at.selectbox(key="grounded_search_mode").select("vector")
        at.number_input(key="grounded_k").set_value(3)
        at.checkbox(key="grounded_rerank").check()

    _run_grounded(backend, configure=configure)

    assert backend.requests[0]["search_mode"] == "vector"
    assert backend.requests[0]["k"] == 3
    assert backend.requests[0]["rerank"] is True


def test_a_short_description_is_rejected_without_calling_the_backend():
    backend = _ok()

    at = _run_grounded(backend, query="Muy corto")

    assert backend.requests == []
    assert any("al menos 20 caracteres" in e.value for e in at.error)


def test_backend_errors_are_shown_with_their_detail():
    backend = _GroundedBackend(
        httpx.Response(502, json={"detail": "Could not generate a valid estimate."})
    )

    at = _run_grounded(backend)

    assert not at.exception
    assert any(
        "Error 502" in e.value and "Could not generate a valid estimate." in e.value
        for e in at.error
    )


def test_connection_failures_are_shown_as_a_readable_error():
    backend = _GroundedBackend(httpx.ConnectError("connection refused"))

    at = _run_grounded(backend)

    assert not at.exception
    assert any("No se pudo conectar con el servicio" in e.value for e in at.error)


def test_the_result_stays_visible_after_the_page_reruns():
    backend = _ok()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="grounded_query").set_value(GROUNDED_QUERY)
        _find_button(at, GROUNDED_BUTTON).click().run()
        at.run()

    assert len(backend.requests) == 1
    assert {m.label: m.value for m in at.metric}["Horas verificadas"] == "220"


# --- Estimation agent tab ---------------------------------------------------

AGENT_BUTTON = "Ejecutar el agente"
AGENT_TRANSCRIPT = "Reunión de descubrimiento. " + "Necesitamos una plataforma con varias piezas. " * 4


def _agent_body(*, stopped="completed", consistent=True) -> dict:
    components = [
        {
            "name": "Order management API",
            "hours": 195.5,
            "reference_budget_ids": ["BUD-2024-006"],
            "rationale": "Comparable order lifecycle scope.",
            "has_references": True,
        },
        {
            "name": "SAP integration",
            "hours": 0.0,
            "reference_budget_ids": [],
            "rationale": "No comparable reference in the archive.",
            "has_references": False,
        },
    ]
    steps = [
        {
            "index": 1,
            "reasoning": "Two components, search both.",
            "action": 'search_budgets({"query": "order API", "filters": null})',
            "observation": "5 items for 'order API'",
        },
        {
            "index": 2,
            "reasoning": "Cost them.",
            "action": "calculate_estimate({})",
            "observation": "total=195.5h across 2 components",
        },
    ]
    return {
        "result": {
            "estimate": {
                "components": components,
                "assumptions": ["No comparable budget found for SAP integration."],
                "summary": "Partial coverage of the archive.",
            },
            "total_hours": 195.5,
            "consistent_with_calculation": consistent,
            "trace": {"steps": steps},
            "iterations": 5,
            "stopped_reason": stopped,
            "search_calls": 9,
            "model": "gpt-5",
            "input_tokens": 46_000,
            "output_tokens": 6_800,
        },
        "rendered_trace": "STEP 1\n  reasoning:   Two components, search both.",
    }


class _AgentBackend(_GroundedBackend):
    def _handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/estimate/agent":
            return _fake_handler(request)
        import json

        self.requests.append(json.loads(request.content))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _agent_ok(**kwargs) -> _AgentBackend:
    return _AgentBackend(httpx.Response(200, json=_agent_body(**kwargs)))


def _run_agent(backend: _AgentBackend, *, transcript=AGENT_TRANSCRIPT, configure=None):
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="agent_transcript").set_value(transcript)
        if configure:
            configure(at)
        _find_button(at, AGENT_BUTTON).click().run()
        return at


def test_agent_tab_shows_totals_components_and_summary():
    at = _run_agent(_agent_ok())

    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total estimado (h)"] == "195.5"
    assert metrics["Iteraciones"] == "5" and metrics["Búsquedas"] == "9"
    assert metrics["Componentes sin referencia"] == "1"
    assert any("Partial coverage of the archive." in m.value for m in at.markdown)
    rows = at.dataframe[-1].value
    assert list(rows["Componente"]) == ["Order management API", "SAP integration"]
    assert list(rows["Estado"]) == ["✅ Con referencia", "➖ Sin referencia"]


def test_agent_tab_flags_components_without_reference_and_lists_assumptions():
    at = _run_agent(_agent_ok())

    assert any("SAP integration" in i.value and "es un mínimo" in i.value for i in at.info)
    assert any("No comparable budget found for SAP integration." in m.value for m in at.markdown)


def test_agent_tab_shows_each_trace_step_with_reasoning_action_and_observation():
    at = _run_agent(_agent_ok())

    labels = [e.label for e in at.expander]
    assert "Paso 1 · search_budgets" in labels and "Paso 2 · calculate_estimate" in labels
    step_one = next(e for e in at.expander if e.label == "Paso 1 · search_budgets")
    assert any("Two components, search both." in m.value for m in step_one.markdown)
    assert any("search_budgets(" in c.value for c in step_one.code)
    assert any("5 items for 'order API'" in c.value for c in step_one.code)
    assert any(label == "📄 Traza completa en texto" for label in labels)


def test_agent_tab_warns_when_the_iteration_cap_was_reached():
    at = _run_agent(_agent_ok(stopped="max_iterations"))

    assert any("tope de iteraciones" in w.value for w in at.warning)


def test_agent_tab_warns_when_final_hours_differ_from_the_last_calculation():
    at = _run_agent(_agent_ok(consistent=False))

    assert any("no coinciden con el último cálculo" in w.value for w in at.warning)


def test_agent_default_request_uses_the_configured_model_and_effort():
    backend = _agent_ok()
    _run_agent(backend)

    assert backend.requests == [
        {"transcript": AGENT_TRANSCRIPT, "model": "gpt-5", "effort": "medium"}
    ]


def test_agent_chosen_model_and_effort_are_sent_to_the_backend():
    backend = _agent_ok()

    def configure(at):
        at.selectbox(key="agent_model").select("gpt-5-mini")
        at.selectbox(key="agent_effort").select("low")

    _run_agent(backend, configure=configure)

    assert backend.requests[0]["model"] == "gpt-5-mini" and backend.requests[0]["effort"] == "low"


def test_agent_short_transcript_is_rejected_without_calling_the_backend():
    backend = _agent_ok()
    at = _run_agent(backend, transcript="Muy corta")

    assert backend.requests == []
    assert any("al menos 50 caracteres" in e.value for e in at.error)


def test_agent_backend_errors_are_shown_with_their_detail():
    backend = _AgentBackend(
        httpx.Response(502, json={"detail": "The agent could not produce an estimate."})
    )
    at = _run_agent(backend)

    assert not at.exception
    assert any("Error 502" in e.value and "could not produce" in e.value for e in at.error)


def test_agent_connection_failures_are_shown_as_a_readable_error():
    at = _run_agent(_AgentBackend(httpx.ConnectError("connection refused")))

    assert not at.exception
    assert any("No se pudo conectar con el servicio" in e.value for e in at.error)


def test_agent_sample_selector_loads_the_example_transcript_into_the_text_box():
    with patch("httpx.Client", side_effect=_mock_httpx_client):
        at = AppTest.from_file(APP_PATH).run()
        at.selectbox(key="agent_sample").select("Ejemplo simple (1 componente)").run()

    assert not at.exception
    assert "Clínica Mirador" in at.text_area(key="agent_transcript").value


def test_agent_result_stays_visible_after_the_page_reruns():
    backend = _agent_ok()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="agent_transcript").set_value(AGENT_TRANSCRIPT)
        _find_button(at, AGENT_BUTTON).click().run()
        at.run()

    assert len(backend.requests) == 1
    assert {m.label: m.value for m in at.metric}["Total estimado (h)"] == "195.5"


# --- Estimation graph tab ---------------------------------------------------

GRAPH_BUTTON = "Ejecutar el grafo"
LOOKUP_BUTTON = "Consultar estado guardado"
GRAPH_TRANSCRIPT = "Reunión de descubrimiento con un cliente que necesita una API de pedidos y una integración con SAP."
GRAPH_ID = "3f2c1a9e-0000-4000-8000-000000000001"


def _graph_body(*, status="needs_review") -> dict:
    issues = (
        [{"component": "SAP integration", "code": "no_reference", "message": "No comparable budget was found."}]
        if status == "needs_review"
        else []
    )
    return {
        "estimation_id": GRAPH_ID,
        "status": status,
        "estimate": {
            "components": [
                {
                    "name": "Order management API",
                    "category": "backend",
                    "hours": 172.5,
                    "reference_budget_ids": ["BUD-2024-007"],
                    "reference_hours": [150.0],
                    "rationale": "Covers batching of orders into delivery runs.",
                    "has_references": True,
                },
                {
                    "name": "SAP integration",
                    "category": "integration",
                    "hours": 0.0 if issues else 90.0,
                    "reference_budget_ids": [] if issues else ["BUD-2024-009"],
                    "reference_hours": [] if issues else [78.0],
                    "rationale": "No comparable reference.",
                    "has_references": not issues,
                },
            ],
            "total_hours": 172.5 if issues else 262.5,
            "unbudgeted_components": ["SAP integration"] if issues else [],
            "assumptions": ["Cloud hosting is assumed."],
        },
        "validation": {"valid": not issues, "issues": issues, "summary": "s"},
        "requirements": ["Order API", "SAP integration"],
        "components": [],
        "errors": ["Search failed for 'X': ConnectionError."] if issues else [],
    }


def _graph_state_body() -> dict:
    return {
        "estimation_id": GRAPH_ID,
        "next_nodes": [],
        "values": {"status": "needs_review", "budget_matches": [{}, {}, {}], "errors": ["e"]},
    }


class _GraphBackend(_GroundedBackend):
    def __init__(self, response, state_response=None):
        super().__init__(response)
        self.state_response = state_response
        self.lookups: list[str] = []

    def _handler(self, request: httpx.Request) -> httpx.Response:
        import json

        path = request.url.path
        if path == "/estimate/graph":
            self.requests.append(json.loads(request.content))
            if isinstance(self.response, Exception):
                raise self.response
            return self.response
        if path.startswith("/estimate/graph/"):
            self.lookups.append(path.rsplit("/", 1)[1])
            return self.state_response
        return _fake_handler(request)


def _graph_ok(**kwargs) -> _GraphBackend:
    return _GraphBackend(
        httpx.Response(200, json=_graph_body(**kwargs)), httpx.Response(200, json=_graph_state_body())
    )


def _run_graph(backend: _GraphBackend, *, transcript=GRAPH_TRANSCRIPT):
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="graph_transcript").set_value(transcript)
        _find_button(at, GRAPH_BUTTON).click().run()
        return at


def test_graph_tab_shows_status_totals_and_one_row_per_component():
    at = _run_graph(_graph_ok())

    assert not at.exception
    assert any("Requiere revisión" in w.value and "1 problema" in w.value for w in at.warning)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total estimado (h)"] == "172.5"
    assert metrics["Requisitos"] == "2" and metrics["Componentes"] == "2"
    assert metrics["Componentes sin referencia"] == "1"
    rows = at.dataframe[-1].value
    assert list(rows["Componente"]) == ["Order management API", "SAP integration"]
    assert list(rows["Categoría"]) == ["backend", "integration"]
    assert list(rows["Estado"]) == ["✅ Con referencia", "➖ Sin referencia"]


def test_graph_tab_lists_validation_issues_warnings_and_assumptions():
    at = _run_graph(_graph_ok())

    texts = "\n".join(m.value for m in at.markdown)
    assert "`no_reference` · SAP integration: No comparable budget was found." in texts
    assert "Search failed for 'X': ConnectionError." in texts
    assert "Cloud hosting is assumed." in texts
    assert any("es un mínimo" in i.value for i in at.info)


def test_graph_tab_shows_a_validated_run_as_success():
    at = _run_graph(_graph_ok(status="validated"))

    assert any("Estimación validada" in s.value for s in at.success)
    assert not any("Requiere revisión" in w.value for w in at.warning)


def test_graph_request_carries_only_the_transcript():
    backend = _graph_ok()
    _run_graph(backend)

    assert backend.requests == [{"transcript": GRAPH_TRANSCRIPT}]


def test_graph_short_transcript_is_rejected_without_calling_the_backend():
    backend = _graph_ok()
    at = _run_graph(backend, transcript="Muy corta")

    assert backend.requests == []
    assert any("al menos" in e.value for e in at.error)


def test_graph_backend_errors_are_shown_with_their_detail():
    backend = _GraphBackend(httpx.Response(502, json={"detail": "The graph could not produce an estimate."}))
    at = _run_graph(backend)

    assert any("502" in e.value and "could not produce an estimate" in e.value for e in at.error)


def test_graph_connection_failures_are_shown_as_a_readable_error():
    at = _run_graph(_GraphBackend(httpx.ConnectError("connection refused")))

    assert any("No se pudo conectar con el servicio" in e.value for e in at.error)


def test_graph_sample_selector_loads_the_example_transcript_into_the_text_box():
    with patch("httpx.Client", side_effect=_mock_httpx_client):
        at = AppTest.from_file(APP_PATH).run()
        at.selectbox(key="graph_sample").select("Ejemplo complejo: plataforma logística").run()

    assert not at.exception
    assert "RUTA" in at.text_area(key="graph_transcript").value


def test_graph_lookup_is_prefilled_with_the_id_of_the_run_and_reads_the_saved_state():
    backend = _graph_ok()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="graph_transcript").set_value(GRAPH_TRANSCRIPT)
        _find_button(at, GRAPH_BUTTON).click().run()
        assert at.text_input(key="graph_lookup_id").value == GRAPH_ID
        _find_button(at, LOOKUP_BUTTON).click().run()

    assert backend.lookups == [GRAPH_ID]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Referencias acumuladas"] == "3"
    assert metrics["Nodos pendientes"] == "0"


def test_graph_lookup_of_an_unknown_id_is_a_readable_error():
    backend = _GraphBackend(
        httpx.Response(200, json=_graph_body()), httpx.Response(404, json={"detail": "No execution found for that id."})
    )
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_input(key="graph_lookup_id").set_value("nope")
        _find_button(at, LOOKUP_BUTTON).click().run()

    assert any("404" in e.value and "No execution found" in e.value for e in at.error)


def test_graph_lookup_without_an_id_asks_for_one_and_does_not_call_the_backend():
    backend = _graph_ok()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        _find_button(at, LOOKUP_BUTTON).click().run()

    assert backend.lookups == []
    assert any("Indica el identificador" in e.value for e in at.error)


def test_graph_result_stays_visible_after_the_page_reruns():
    backend = _graph_ok()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="graph_transcript").set_value(GRAPH_TRANSCRIPT)
        _find_button(at, GRAPH_BUTTON).click().run()
        at.run()

    assert {m.label: m.value for m in at.metric}["Total estimado (h)"] == "172.5"
    assert len(backend.requests) == 1


# --- Agents tab: supervisor, specialists and human review ---
AGENTS_BUTTON = "Ejecutar los agentes"
AGENTS_LOAD_BUTTON = "Cargar ejecución"
AGENTS_RESUME_BUTTON = "Enviar decisión y reanudar"
AGENTS_ID = "7d1e5b20-0000-4000-8000-000000000002"
AGENTS_TRANSCRIPT = "Reunión de descubrimiento: una plataforma de reparto con integración SAP y panel de control."


def _agents_body(*, paused: bool, decision: dict | None = None, violations: bool = False) -> dict:
    components = [
        {
            "name": "Core API",
            "category": "backend",
            "hours": 172.5,
            "reference_budget_ids": ["BUD-1", "BUD-2"],
            "reference_hours": [100.0, 200.0],
            "rationale": "fits",
            "has_references": True,
        },
        {
            "name": "SAP sync",
            "category": "integration",
            "hours": 120.0 if decision and decision["decision"] == "adjust" else 0.0,
            "reference_budget_ids": [],
            "reference_hours": [],
            "rationale": "none comparable",
            "has_references": False,
            **({"adjusted_by_human": True} if decision and decision["decision"] == "adjust" else {}),
        },
    ]
    estimate = {
        "components": components,
        "total_hours": 292.5 if decision and decision["decision"] == "adjust" else 172.5,
        "unbudgeted_components": ["SAP sync"],
        "assumptions": [],
    }
    reasons = ["confidence 0.40 is below the 0.60 threshold", "1 component(s) have no precedent: SAP sync"]
    status = "awaiting_human_review" if paused else ("rejected" if decision and decision["decision"] == "reject" else "validated")
    row = lambda step, agent, reason, source="llm": {"step": step, "next_agent": agent, "reason": reason, "source": source}  # noqa: E731
    return {
        "estimation_id": AGENTS_ID,
        "state": "paused" if paused else "completed",
        "status": status,
        "pending_review": (
            {"reasons": reasons, "confidence": 0.4, "threshold": 0.6, "estimate": estimate, "validation": None}
            if paused
            else None
        ),
        "estimate": estimate,
        "confidence": 0.4,
        "validation": {"valid": False, "issues": [], "summary": "s"},
        "requirements": ["Order API"],
        "components": [],
        "human_decision": decision,
        "routing_history": [
            row(0, "requirements_extractor", "nothing extracted yet"),
            row(1, "budget_searcher", "components exist", "fallback"),
            row(2, "finish", "validated"),
        ],
        "agent_contributions": [
            {
                "step": 0,
                "agent": "requirements_extractor",
                "action": "classify_components",
                "tool": None,
                "outcome": "ok",
                "summary": "2 components",
                "args_digest": None,
                "duration_ms": 12,
            }
        ],
        "privilege_violations": (
            [{"step": 1, "agent": "estimate_generator", "action": "tool:search_budgets", "outcome": "denied"}]
            if violations
            else []
        ),
        "errors": [],
    }


class _AgentsBackend(_GroundedBackend):
    def __init__(self, start, resume=None, read=None):
        super().__init__(start)
        self.resume_response, self.read_response = resume, read
        self.resumes: list[dict] = []
        self.reads: list[str] = []

    def _handler(self, request: httpx.Request) -> httpx.Response:
        import json

        path = request.url.path
        if path == "/estimate/agents":
            self.requests.append(json.loads(request.content))
            if isinstance(self.response, Exception):
                raise self.response
            return self.response
        if path.startswith("/estimate/agents/") and path.endswith("/resume"):
            self.resumes.append(json.loads(request.content))
            return self.resume_response
        if path.startswith("/estimate/agents/"):
            self.reads.append(path.rsplit("/", 1)[1])
            return self.read_response
        return _fake_handler(request)


def _paused_backend(**kwargs) -> _AgentsBackend:
    resumed = _agents_body(paused=False, decision={"decision": "approve", "component_hours": {}, "note": ""})
    return _AgentsBackend(
        httpx.Response(200, json=_agents_body(paused=True, **kwargs)),
        resume=httpx.Response(200, json=resumed),
        read=httpx.Response(200, json=_agents_body(paused=True)),
    )


def _run_agents(backend: _AgentsBackend, *, transcript=AGENTS_TRANSCRIPT):
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="agents_transcript").set_value(transcript)
        _find_button(at, AGENTS_BUTTON).click().run()
        return at


def test_agents_tab_shows_the_pause_its_reasons_and_the_review_form():
    at = _run_agents(_paused_backend())

    assert not at.exception
    assert any("requiere revisión humana" in w.value for w in at.warning)
    assert any("confidence 0.40 is below" in m.value for m in at.markdown)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total estimado (h)"] == "172.5" and metrics["Confianza"] == "0.40"
    assert metrics["Sin referencia"] == "1"
    assert at.radio(key=f"agents_action_{AGENTS_ID}").value == "Aprobar"
    assert at.number_input(key=f"agents_hours_{AGENTS_ID}_1").value == 0.0


def test_agents_tab_lists_the_supervisors_decisions_and_who_made_them():
    at = _run_agents(_paused_backend())

    routing = next(df.value for df in at.dataframe if "Siguiente" in df.value.columns)
    assert list(routing["Siguiente"]) == ["requirements_extractor", "budget_searcher", "finish"]
    assert list(routing["Decidió"]) == ["llm", "fallback", "llm"]


def test_agents_tab_flags_calls_outside_the_declared_privilege():
    at = _run_agents(_paused_backend(violations=True))

    assert any("fuera del privilegio" in e.value for e in at.error)


def test_a_finished_run_has_no_review_form():
    done = _AgentsBackend(httpx.Response(200, json=_agents_body(paused=False, decision={"decision": "approve"})))
    at = _run_agents(done)

    assert any("Estimación validada" in s.value for s in at.success)
    assert len(at.radio) == 0


def test_approving_resumes_the_run_and_shows_the_final_estimate():
    backend = _paused_backend()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="agents_transcript").set_value(AGENTS_TRANSCRIPT)
        _find_button(at, AGENTS_BUTTON).click().run()
        at.text_input(key=f"agents_note_{AGENTS_ID}").set_value("looks fine")
        _find_button(at, AGENTS_RESUME_BUTTON).click().run()

    assert backend.resumes == [{"decision": "approve", "component_hours": {}, "note": "looks fine"}]
    assert any("Estimación validada" in s.value for s in at.success)
    assert len(at.radio) == 0


def test_adjusting_sends_only_the_hours_the_reviewer_changed():
    backend = _paused_backend()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="agents_transcript").set_value(AGENTS_TRANSCRIPT)
        _find_button(at, AGENTS_BUTTON).click().run()
        at.radio(key=f"agents_action_{AGENTS_ID}").set_value("Ajustar horas")
        at.number_input(key=f"agents_hours_{AGENTS_ID}_1").set_value(120.0)
        _find_button(at, AGENTS_RESUME_BUTTON).click().run()

    assert backend.resumes[0]["decision"] == "adjust"
    assert backend.resumes[0]["component_hours"] == {"SAP sync": 120.0}


def test_rejecting_sends_the_decision_without_adjustments():
    backend = _paused_backend()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="agents_transcript").set_value(AGENTS_TRANSCRIPT)
        _find_button(at, AGENTS_BUTTON).click().run()
        at.radio(key=f"agents_action_{AGENTS_ID}").set_value("Rechazar")
        at.number_input(key=f"agents_hours_{AGENTS_ID}_1").set_value(999.0)
        _find_button(at, AGENTS_RESUME_BUTTON).click().run()

    assert backend.resumes[0] == {"decision": "reject", "component_hours": {}, "note": ""}


def test_a_failed_resume_is_shown_and_the_review_stays_available():
    backend = _paused_backend()
    backend.resume_response = httpx.Response(409, json={"detail": "That execution is not waiting for a review."})
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="agents_transcript").set_value(AGENTS_TRANSCRIPT)
        _find_button(at, AGENTS_BUTTON).click().run()
        _find_button(at, AGENTS_RESUME_BUTTON).click().run()

    assert any("409" in e.value and "not waiting" in e.value for e in at.error)
    assert at.radio(key=f"agents_action_{AGENTS_ID}").value == "Aprobar"


def test_agents_request_carries_only_the_transcript():
    backend = _paused_backend()
    _run_agents(backend)

    assert backend.requests == [{"transcript": AGENTS_TRANSCRIPT}]


def test_agents_short_transcript_is_rejected_without_calling_the_backend():
    backend = _paused_backend()
    at = _run_agents(backend, transcript="corta")

    assert backend.requests == []
    assert any("al menos" in e.value for e in at.error)


def test_agents_backend_errors_and_connection_failures_are_readable():
    at = _run_agents(_AgentsBackend(httpx.Response(502, json={"detail": "The agents could not produce an estimate."})))
    assert any("502" in e.value and "could not produce" in e.value for e in at.error)

    at = _run_agents(_AgentsBackend(httpx.ConnectError("connection refused")))
    assert any("No se pudo conectar con el servicio" in e.value for e in at.error)


def test_agents_sample_selector_loads_the_edge_case_transcript():
    with patch("httpx.Client", side_effect=_mock_httpx_client):
        at = AppTest.from_file(APP_PATH).run()
        at.selectbox(key="agents_sample").select("Caso límite sin precedente (se espera una pausa)").run()

    assert not at.exception
    assert "ORBITA" in at.text_area(key="agents_transcript").value


def test_a_paused_run_can_be_recovered_by_its_id_and_reviewed():
    backend = _paused_backend()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_input(key="agents_lookup_id").set_value(AGENTS_ID)
        _find_button(at, AGENTS_LOAD_BUTTON).click().run()

    assert backend.reads == [AGENTS_ID]
    assert at.radio(key=f"agents_action_{AGENTS_ID}").value == "Aprobar"


def test_agents_lookup_without_an_id_asks_for_one_and_an_unknown_id_is_readable():
    backend = _paused_backend()
    backend.read_response = httpx.Response(404, json={"detail": "No execution found for that id."})
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        _find_button(at, AGENTS_LOAD_BUTTON).click().run()
        assert backend.reads == [] and any("Indica el identificador" in e.value for e in at.error)
        at.text_input(key="agents_lookup_id").set_value("nope")
        _find_button(at, AGENTS_LOAD_BUTTON).click().run()

    assert any("404" in e.value and "No execution found" in e.value for e in at.error)


def test_agents_result_stays_visible_after_the_page_reruns():
    backend = _paused_backend()
    with patch("httpx.Client", side_effect=backend.factory):
        at = AppTest.from_file(APP_PATH).run()
        at.text_area(key="agents_transcript").set_value(AGENTS_TRANSCRIPT)
        _find_button(at, AGENTS_BUTTON).click().run()
        at.run()

    assert {m.label: m.value for m in at.metric}["Total estimado (h)"] == "172.5"
    assert len(backend.requests) == 1


def _monitor_handler(summary: dict):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics/summary":
            return httpx.Response(200, json=summary)
        return _fake_handler(request)

    return handler


def _client_factory(handler):
    def factory(*args, **kwargs):
        kwargs.pop("base_url", None)
        return _RealClient(transport=httpx.MockTransport(handler), **kwargs)

    return factory


def test_monitor_tab_shows_the_three_signals():
    summary = {
        "requests": 4, "errors": 1, "error_rate": 0.25,
        "latency_ms": {"mean": 1150.0, "p95": 4000.0, "max": 4000.0},
        "cost_usd": {"mean_per_request": 0.0075, "total": 0.03},
        "tokens": {"input": 40, "output": 20},
        "by_endpoint": [{"endpoint": "/estimate/grounded", "requests": 4, "errors": 1,
                         "mean_latency_ms": 1150.0, "p95_latency_ms": 4000.0, "mean_cost_usd": 0.0075}],
        "recent": [{"timestamp": "2026-01-01T00:00:00+00:00", "endpoint": "/estimate/grounded", "status": 200,
                    "latency_ms": 100.0, "estimated_cost_usd": 0.01}],
    }
    with patch("httpx.Client", side_effect=_client_factory(_monitor_handler(summary))):
        at = AppTest.from_file(APP_PATH).run()
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Tasa de error"] == "25.0%"
    assert values["Latencia media / p95"] == "1150 / 4000 ms"
    assert values["Coste por petición"] == "$0.0075"


def test_monitor_tab_explains_when_there_is_no_data():
    with patch("httpx.Client", side_effect=_mock_httpx_client):
        at = AppTest.from_file(APP_PATH).run()
    assert any("Todavía no hay peticiones" in i.value for i in at.info)
