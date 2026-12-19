"""Token de servicio: quién puede hablar con el servicio IA.

Dos bloques. El primero prueba el middleware en una aplicación mínima, aislada,
para fijar su comportamiento sin depender del resto. El segundo lo prueba sobre la
aplicación real, que es donde importa: que ninguna ruta quede sin proteger.
"""

import secrets

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from app.main import app as real_app
from app.service_token import (
    EXEMPT_PATHS,
    SERVICE_TOKEN_HEADER,
    ServiceTokenMiddleware,
    ensure_token_configured,
    service_headers,
)

TOKEN = "token-de-prueba-0123456789abcdef"
GOOD = {SERVICE_TOKEN_HEADER: TOKEN}


def _mini_app(token_getter) -> FastAPI:
    mini = FastAPI()
    mini.add_middleware(ServiceTokenMiddleware, token_getter=token_getter)

    @mini.get("/health")
    def health():
        return {"status": "ok"}

    @mini.get("/private")
    def private():
        return {"secret": "datos"}

    @mini.post("/private")
    def private_post():
        return {"created": True}

    @mini.get("/stream")
    def stream():
        return StreamingResponse((f"parte-{i};".encode() for i in range(5)), media_type="text/plain")

    return mini


@pytest.fixture
def protected() -> TestClient:
    return TestClient(_mini_app(lambda: TOKEN))


# --- comportamiento del middleware -------------------------------------------------
def test_request_without_token_is_rejected(protected):
    response = protected.get("/private")
    assert response.status_code == 401
    assert response.json()["detail"]["reason"] == "invalid_service_token"
    assert response.headers["www-authenticate"] == SERVICE_TOKEN_HEADER


def test_request_with_wrong_token_is_rejected(protected):
    assert protected.get("/private", headers={SERVICE_TOKEN_HEADER: TOKEN[:-1] + "x"}).status_code == 401


def test_request_with_correct_token_passes(protected):
    response = protected.get("/private", headers=GOOD)
    assert response.status_code == 200
    assert response.json() == {"secret": "datos"}


def test_every_method_is_protected_not_only_get(protected):
    assert protected.post("/private").status_code == 401
    assert protected.post("/private", headers=GOOD).status_code == 200


def test_health_is_reachable_without_token(protected):
    """El HEALTHCHECK de Docker no puede llevar credenciales."""
    assert protected.get("/health").status_code == 200


def test_token_check_is_off_when_no_token_is_configured():
    for unset in (None, ""):
        open_client = TestClient(_mini_app(lambda unset=unset: unset or None))
        assert open_client.get("/private").status_code == 200


def test_cors_preflight_is_not_blocked(protected):
    """El navegador no envía cabeceras propias en el preflight."""
    assert protected.options("/private").status_code != 401


def test_non_ascii_header_is_rejected_not_a_server_error(protected):
    """`compare_digest` con `str` lanzaría TypeError ante caracteres no ASCII."""
    response = protected.get("/private", headers=[(SERVICE_TOKEN_HEADER.encode(), "ñandú-€".encode())])
    assert response.status_code == 401


def test_streaming_response_passes_through_untouched(protected):
    response = protected.get("/stream", headers=GOOD)
    assert response.status_code == 200
    assert response.text == "parte-0;parte-1;parte-2;parte-3;parte-4;"


def test_comparison_is_constant_time(protected, monkeypatch):
    calls = []
    real = secrets.compare_digest
    monkeypatch.setattr(secrets, "compare_digest", lambda a, b: calls.append((a, b)) or real(a, b))
    protected.get("/private", headers=GOOD)
    assert calls, "se debe comparar con secrets.compare_digest, no con =="


def test_rejection_is_logged_without_the_secret(protected):
    with capture_logs() as logs:
        protected.get("/private")
        protected.get("/private", headers={SERVICE_TOKEN_HEADER: "intento-con-valor-secreto-wrong"})
    rejected = [entry for entry in logs if entry["event"] == "service_token_rejected"]
    assert [entry["reason"] for entry in rejected] == ["missing", "mismatch"]
    rendered = str(logs)
    assert TOKEN not in rendered
    assert "intento-con-valor-secreto-wrong" not in rendered


def test_response_never_echoes_the_token(protected):
    body = protected.get("/private", headers={SERVICE_TOKEN_HEADER: "otro-valor"}).text
    assert TOKEN not in body and "otro-valor" not in body


# --- sobre la aplicación real --------------------------------------------------------
@pytest.fixture
def real_client(monkeypatch) -> TestClient:
    monkeypatch.setattr("app.config.settings.ai_service_token", TOKEN)
    # Sin `with`: no se ejecuta el lifespan (Postgres), que aquí no hace falta.
    return TestClient(real_app)


def test_exempt_paths_open_on_the_real_app(real_client):
    assert real_client.get("/health").status_code == 200
    assert real_client.get("/docs").status_code == 200
    assert real_client.get("/openapi.json").status_code == 200


def test_no_route_of_the_real_app_is_left_unprotected(real_client):
    """Recorre todas las rutas que publica openapi.json: sin token, ninguna puede
    responder algo distinto de 401. Una ruta futura que se cuele rompe este test.

    Se usa openapi.json y no `app.routes` porque FastAPI no expone ahí las rutas de
    los routers incluidos. Limitación: una ruta con `include_in_schema=False` no
    aparecería; el middleware la cubre igualmente, pero este test no la vería."""
    schema = real_client.get("/openapi.json").json()
    checked = []
    for path, operations in schema["paths"].items():
        if path in EXEMPT_PATHS:
            continue
        concrete = path.replace("{", "x").replace("}", "x")  # /sessions/{id} -> /sessions/xidx
        for method in operations:
            if method not in {"get", "post", "put", "patch", "delete"}:
                continue
            response = real_client.request(method.upper(), concrete)
            assert response.status_code == 401, f"{method.upper()} {path} responde sin token"
            checked.append((method, path))
    # Suelo, no igualdad: si se añaden rutas el test sigue valiendo; si el recorrido
    # dejara de encontrarlas, fallaría en vez de pasar vacío.
    assert len(checked) >= 14, f"solo se revisaron {len(checked)} rutas: {checked}"


def test_real_app_accepts_the_token(real_client):
    """Con el token correcto la petición llega a la ruta (aquí falla por validación,
    422, y no por autenticación)."""
    response = real_client.post("/estimate/grounded", headers=GOOD, json={})
    assert response.status_code == 422


# --- el lado cliente -------------------------------------------------------------------
def test_service_headers_carry_the_configured_token(monkeypatch):
    monkeypatch.setattr("app.config.settings.ai_service_token", TOKEN)
    assert service_headers() == GOOD


@pytest.mark.parametrize("unset", [None, ""])
def test_service_headers_are_empty_without_token(monkeypatch, unset):
    monkeypatch.setattr("app.config.settings.ai_service_token", unset)
    assert service_headers() == {}


# --- arranque: un token vacío no puede pasar en silencio ------------------------------
def test_startup_refuses_without_token_when_required(monkeypatch):
    monkeypatch.setattr("app.config.settings.ai_service_token", None)
    monkeypatch.setattr("app.config.settings.require_service_token", True)
    with pytest.raises(RuntimeError, match="AI_SERVICE_TOKEN"):
        ensure_token_configured()


def test_startup_refuses_with_empty_string_token_when_required(monkeypatch):
    monkeypatch.setattr("app.config.settings.ai_service_token", "")
    monkeypatch.setattr("app.config.settings.require_service_token", True)
    with pytest.raises(RuntimeError):
        ensure_token_configured()


def test_startup_accepts_a_configured_token_when_required(monkeypatch):
    monkeypatch.setattr("app.config.settings.ai_service_token", TOKEN)
    monkeypatch.setattr("app.config.settings.require_service_token", True)
    ensure_token_configured()


def test_startup_only_warns_without_token_in_local_mode(monkeypatch):
    """En local (sin la bandera) un token vacío es una comodidad, pero avisa."""
    monkeypatch.setattr("app.config.settings.ai_service_token", None)
    monkeypatch.setattr("app.config.settings.require_service_token", False)
    with capture_logs() as logs:
        ensure_token_configured()
    assert [entry["event"] for entry in logs] == ["service_token_disabled"]
