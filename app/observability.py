"""Señales por petición de estimación: latencia, tokens, coste y estado.

Dos piezas:

* `record_llm_usage` lo llama `llm_service` tras cada llamada al modelo (o acierto
  de caché) y acumula tokens y coste en un contador asociado a la petición en curso.
  Va en una `ContextVar` para que el servicio de LLM no necesite conocer la petición.
* `RequestMetricsMiddleware` envuelve la petición completa: mide la latencia, toma
  el estado HTTP real y, al terminar, escribe un evento con lo acumulado.

Se mide en un middleware y no dentro de cada endpoint porque los endpoints
convierten los fallos en `HTTPException` en muchos puntos distintos: un middleware
ve el estado final de todos ellos sin tocarlos, y cubre los endpoints nuevos.

La métrica de calidad no vive aquí: `/health` no llama al modelo y esta capa solo
dice cuánto tarda y cuesta, no si la estimación es buena. Eso lo mide el conjunto
de referencia (`evals/run.py`).
"""

import re
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.metrics_store import append_event

logger = structlog.get_logger("estimator.metrics")

# Rutas POST que producen una estimación, normalizadas para agrupar (el id de
# sesión no es una dimensión útil: crearía una serie por cada sesión).
_TRACKED = (
    (re.compile(r"^/api/v1/estimate$"), "/api/v1/estimate"),
    (re.compile(r"^/api/v1/sessions/[^/]+/estimate$"), "/api/v1/sessions/{id}/estimate"),
    (re.compile(r"^/api/v1/sessions/[^/]+/estimate-acb$"), "/api/v1/sessions/{id}/estimate-acb"),
    (re.compile(r"^/estimate/grounded$"), "/estimate/grounded"),
    (re.compile(r"^/estimate/agent$"), "/estimate/agent"),
    (re.compile(r"^/estimate/graph$"), "/estimate/graph"),
    (re.compile(r"^/estimate/agents$"), "/estimate/agents"),
    (re.compile(r"^/estimate/agents/[^/]+/resume$"), "/estimate/agents/{id}/resume"),
)


def tracked_endpoint(method: str, path: str) -> str | None:
    if method != "POST":
        return None
    for pattern, label in _TRACKED:
        if pattern.match(path):
            return label
    return None


@dataclass
class RequestUsage:
    llm_calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


_usage: ContextVar[RequestUsage | None] = ContextVar("request_usage", default=None)


def cost_from_tokens(model: str | None, prompt_tokens: int, completion_tokens: int, fallback: float | None) -> float:
    """Coste a partir de los tokens y el precio por token del modelo.

    No se usa el `response_cost` que informa el proveedor porque, con reintentos de
    validación, los tokens que devuelve Instructor son la suma de todos los intentos
    y ese coste es solo el de la última llamada: medido, un caso de 29 920 tokens
    constaba como $0,0008 cuando eran $0,0060. Derivarlo de los tokens mantiene las
    dos cifras coherentes. Si el modelo no está en la tabla de precios, se usa el que
    informó el proveedor y, si tampoco hay, 0 (no se inventa)."""
    if model:
        try:
            from litellm import cost_per_token

            prompt_cost, completion_cost = cost_per_token(
                model=model, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
            )
            return prompt_cost + completion_cost
        except Exception:  # modelo sin precio conocido
            pass
    return fallback or 0.0


def record_llm_usage(
    *, prompt_tokens: int, completion_tokens: int, cost_usd: float | None, cached: bool, model: str | None = None
) -> None:
    """Suma una llamada al contador de la petición en curso (si lo hay: fuera de una
    petición rastreada, p. ej. un script, no hace nada).

    Un acierto de caché no consume tokens ni dinero, así que solo se cuenta como
    acierto: los tokens de la respuesta cacheada no se suman al coste."""
    usage = _usage.get()
    if usage is None:
        return
    if cached:
        usage.cache_hits += 1
        return
    usage.llm_calls += 1
    usage.prompt_tokens += prompt_tokens
    usage.completion_tokens += completion_tokens
    usage.cost_usd += cost_from_tokens(model, prompt_tokens, completion_tokens, cost_usd)


class RequestMetricsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        endpoint = tracked_endpoint(scope.get("method", ""), scope.get("path", "")) if scope["type"] == "http" else None
        if endpoint is None:
            await self.app(scope, receive, send)
            return

        usage = RequestUsage()
        token = _usage.set(usage)
        status = 500  # si la aplicación lanza una excepción sin respuesta, el cliente recibe un 500
        started = time.perf_counter()

        async def capture(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
            _usage.reset(token)
            event = {
                "request_id": uuid.uuid4().hex[:12],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "endpoint": endpoint,
                "status": status,
                "latency_ms": latency_ms,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "estimated_cost_usd": round(usage.cost_usd, 6),
                "llm_calls": usage.llm_calls,
                "cache_hits": usage.cache_hits,
            }
            append_event(event)
            logger.info("estimate_request", **event)
