import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# Establecemos claves dummy para el entorno de test
os.environ["OPENAI_API_KEY"] = "sk-mock-openai-test-key"
os.environ["ANTHROPIC_API_KEY"] = "sk-mock-anthropic-test-key"

from app.main import app


@pytest.fixture(autouse=True)
def _no_service_token_by_default(monkeypatch):
    """Sin token de servicio salvo que el test lo active. `AI_SERVICE_TOKEN` suele
    estar en el .env (lo exige Docker) y pydantic lo lee al importar la
    configuración: sin esto, toda la suite recibiría 401 en cuanto alguien lo
    defina en su máquina. Los tests de tests/test_service_token.py lo activan
    explícitamente."""
    monkeypatch.setattr("app.config.settings.ai_service_token", None)


@pytest.fixture(autouse=True)
def _metrics_to_tmp(monkeypatch, tmp_path):
    """Las métricas por petición se escriben en un fichero: que los tests no
    ensucien el del desarrollador ni se contaminen entre sí."""
    monkeypatch.setattr("app.config.settings.metrics_log_path", str(tmp_path / "requests.jsonl"))


@pytest.fixture(autouse=True)
def _disable_semantic_cache_by_default():
    """La cache semántica construye su vectorizer haciendo una llamada real
    a embeddings de OpenAI (para detectar la dimensión del modelo) -- con
    la API key dummy de test eso es una llamada de red que siempre falla
    (se degrada bien, pero cuesta ~decenas de segundos de retries/backoff).
    La deshabilitamos por default; los tests que sí quieren ejercitarla
    (tests/test_semantic_cache.py) la mockean explícitamente por su cuenta."""
    with patch("app.routers.estimations.get_semantic_cache", return_value=None):
        yield


@pytest.fixture
def client():
    """Cliente de pruebas para interactuar con la API FastAPI en memoria.

    Se usa como context manager (no un TestClient suelto) para que todas las
    llamadas dentro de un mismo test compartan un único event loop. Si no,
    cualquier código async con estado persistente entre llamadas (como nuestro
    cliente de Redis) puede terminar atado a un loop ya cerrado.
    """
    with TestClient(app) as test_client:
        yield test_client
