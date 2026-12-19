from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    app_env: str = "development"
    log_level: str = "DEBUG"
    # Secreto compartido entre el cliente y el servicio IA (cabecera
    # X-Service-Token). Vacío o ausente desactiva la comprobación: solo para
    # desarrollo local y tests. Ver app/service_token.py.
    ai_service_token: str | None = None
    # Si es True, el servicio se niega a arrancar sin token en lugar de aceptar
    # peticiones sin autenticar. La imagen de Docker la activa; en local queda
    # desactivada para poder usar `uv run uvicorn` sin configuración.
    require_service_token: bool = False
    # Dónde se anotan las métricas por petición (JSON Lines). En Docker apunta a un
    # volumen para que sobrevivan a un reinicio. Ver app/metrics_store.py.
    metrics_log_path: str = "data/metrics/requests.jsonl"
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql+asyncpg://estimator:estimator@localhost:5433/estimator"
    cache_ttl_seconds: int = 86400
    backend_url: str = "http://localhost:8000"
    max_conversation_turns: int = 6
    # Tope duro por adjunto extraído (en caracteres), para proteger la
    # ventana de contexto -- sin esto, un PDF enorme se manda entero al
    # LLM. Es un corte simple a propósito; partir el adjunto en fragmentos
    # relevantes queda como mejora futura.
    max_attachment_chars: int = 60_000

    # --- Cache semántica (requiere redis/redis-stack, no redis:7-alpine) ---
    embedding_model: str = "text-embedding-3-small"
    semantic_cache_threshold: float = 0.85
    semantic_cache_ttl_seconds: int = 86400
    # Si es True, la cache hace el lookup y loguea el score pero nunca sirve
    # el hit -- para calibrar el threshold contra tráfico real antes de
    # activarla.
    semantic_cache_log_only: bool = False

    # --- Compresión de historial (anclas + resumen) y tier dinámico ---
    # Detector de anclas: "heuristic" (regex sobre frases clave) o "llm"
    # (clasificador binario vía Instructor). Heuristic es el default por costo.
    anchor_detection_mode: Literal["heuristic", "llm"] = "heuristic"
    # Modelo barato para llamadas auxiliares (summarizer, anclas en modo
    # "llm", Critic) -- siempre vía OpenAI, sin importar el proveedor
    # primario de estimación.
    compression_model: str = "gpt-4o-mini"
    # Máximo de iteraciones que puede recorrer el Boss (cada iteración = 1
    # llamada al actor + 1 al Critic). 3 es el piso práctico: un borrador
    # inicial + dos reintentos dirigidos. Con solo 2, el actor suele no
    # poder atender todos los issues marcados en el único reintento
    # disponible, y el loop no converge.
    boss_max_iterations: int = 3

    # --- Búsqueda híbrida y reranking sobre el corpus de presupuestos ---
    # Multilingüe y liviano (corre en CPU a latencias razonables para uso
    # didáctico): el corpus (data/budgets_sample.json) está en inglés, pero
    # las transcripciones de cliente que alimentan la búsqueda pueden no
    # estarlo.
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    # Constante de suavizado de Reciprocal Rank Fusion -- 60 es el valor
    # del paper original (Cormack et al.) y el default razonable: un valor
    # alto aplana la curva (un documento necesita rankear bien en AMBAS
    # ramas para ganar), uno bajo deja que un solo primer puesto domine.
    rrf_k: int = 60

    # --- Line-level grounded estimation ---
    # Responses API is OpenAI-only, so this does not follow `llm_provider`.
    grounded_generation_model: str = "gpt-4o-mini"
    # Judge for the RAGAS evaluation; a different (stronger) model than the
    # generator so the pipeline is not grading its own work.
    ragas_judge_model: str = "gpt-4o"

    # --- Estimation agent (manual tool-calling loop) ---
    agent_model: str = "gpt-5"
    agent_reasoning_effort: Literal["minimal", "low", "medium", "high"] = "medium"
    # Hard stop for the loop, in addition to its natural exit.
    agent_max_iterations: int = 10

    # --- Estimation graph (LangGraph, sequential) ---
    # The extraction, classification and selection steps are short
    # structured-output calls, so a small model with low effort is enough;
    # every number in the estimate comes from deterministic code.
    graph_model: str = "gpt-5-mini"
    graph_reasoning_effort: Literal["minimal", "low", "medium", "high"] = "low"
    # Candidate references kept per component after retrieval.
    graph_matches_per_component: int = 4

    # --- Multi-agent estimation (supervisor + specialists) ---
    # "llm": the supervisor asks a model which specialist acts next (guarded by
    # a legality check, a step budget and a deterministic fallback).
    # "rules": the same ladder is followed without any model call.
    multiagent_router: Literal["llm", "rules"] = "llm"
    multiagent_router_model: str = "gpt-5-mini"
    multiagent_router_effort: Literal["minimal", "low", "medium", "high"] = "minimal"
    # Hard ceiling on supervisor decisions per run (bounds loops and spend).
    multiagent_max_steps: int = 8
    # The run pauses for a person when confidence falls below this value ...
    multiagent_confidence_threshold: float = 0.6
    # ... or when more than this many components have no historical reference
    # (they are costed at zero, so the total has a known hole).
    multiagent_max_unbudgeted: int = 0
    # When true a denied tool call raises; otherwise it is recorded and survived.
    multiagent_privilege_strict: bool = False

    # --- Observability (Logfire) ---
    # Without a token nothing leaves the process: spans are only exported when
    # LOGFIRE_TOKEN is present (or when a local exporter is attached).
    logfire_service_name: str = "estimator-ai-service"
    logfire_console: bool = False

    # env_ignore_empty: una variable presente pero vacía (`CACHE_TTL_SECONDS=`) se
    # trata como no definida y conserva su valor por defecto. Sin esto llega como
    # cadena vacía y rompe la validación de los campos numéricos.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)


settings = Settings()