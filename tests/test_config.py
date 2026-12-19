from app.config import Settings


def test_settings_defaults():
    """Verifica que la configuración cargue los valores por defecto esperados."""
    s = Settings()
    assert s.llm_provider in ("openai", "anthropic")
    assert s.app_env is not None
    assert s.log_level is not None


def test_empty_env_vars_are_treated_as_unset(monkeypatch):
    """Una variable presente pero vacía llega al contenedor como cadena vacía
    (`env_file` de Compose, o un `.env` con `CACHE_TTL_SECONDS=`). No debe romper la
    validación de los números ni sustituir el valor por defecto."""
    monkeypatch.setenv("CACHE_TTL_SECONDS", "")
    monkeypatch.setenv("SEMANTIC_CACHE_THRESHOLD", "")
    monkeypatch.setenv("SEMANTIC_CACHE_LOG_ONLY", "")
    monkeypatch.setenv("BOSS_MAX_ITERATIONS", "")
    monkeypatch.setenv("AI_SERVICE_TOKEN", "")
    s = Settings()
    assert s.cache_ttl_seconds == 86400
    assert s.semantic_cache_threshold == 0.85
    assert s.semantic_cache_log_only is False
    assert s.boss_max_iterations == 3
    assert s.ai_service_token is None


def test_non_empty_env_vars_still_override_defaults(monkeypatch):
    monkeypatch.setenv("CACHE_TTL_SECONDS", "60")
    assert Settings().cache_ttl_seconds == 60
