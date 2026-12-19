"""Registro y resumen de las métricas por petición de estimación.

Cada petición escribe una línea JSON en un fichero (JSON Lines). Se eligió un
fichero y no la base de datos por tres razones: no hace falta una migración,
añadir una línea es una operación atómica y barata, y el formato lo puede leer
cualquier herramienta (`jq`, pandas, un panel). El precio es que sirve para una
sola réplica del servicio; con varias habría que mover esto a una base de datos o
a un sistema de métricas.

El fichero no contiene el texto de las peticiones ni de las respuestas: solo
cifras (latencia, tokens, coste, estado). Es deliberado, porque las
transcripciones de reuniones pueden contener datos del cliente.
"""

import json
import math
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.config import settings

_lock = threading.Lock()


def _path() -> Path:
    return Path(settings.metrics_log_path)


def append_event(event: dict[str, Any]) -> None:
    """Añade un evento. Un fallo al escribir nunca debe tumbar la petición."""
    line = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    try:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        # Se pierde un punto de la serie, no la respuesta al usuario.
        pass


def read_events(since: datetime | None = None) -> list[dict[str, Any]]:
    path = _path()
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue  # línea cortada por un cierre brusco
            if since is not None and datetime.fromisoformat(event["timestamp"]) < since:
                continue
            events.append(event)
    return events


def percentile(values: list[float], pct: float) -> float | None:
    """Percentil por rango más cercano: con pocos datos devuelve un valor que
    realmente ocurrió, en lugar de uno interpolado que nunca existió."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _round(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(value, digits)


def summarize(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Las tres señales mínimas (latencia, coste, tasa de error) más el desglose
    por endpoint y la serie temporal que pinta el panel."""
    total = len(events)
    if total == 0:
        return {"requests": 0, "errors": 0, "error_rate": None, "latency_ms": None, "cost_usd": None,
                "tokens": {"input": 0, "output": 0}, "by_endpoint": [], "recent": []}

    errors = [e for e in events if e["status"] != 200]
    latencies = [e["latency_ms"] for e in events]
    costs = [e["estimated_cost_usd"] for e in events]
    by_endpoint: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        by_endpoint.setdefault(event["endpoint"], []).append(event)

    return {
        "requests": total,
        "errors": len(errors),
        "error_rate": len(errors) / total,
        "latency_ms": {
            "mean": _round(sum(latencies) / total),
            "p95": _round(percentile(latencies, 95)),
            "max": _round(max(latencies)),
        },
        "cost_usd": {
            "mean_per_request": round(sum(costs) / total, 6),
            "total": round(sum(costs), 6),
        },
        "tokens": {
            "input": sum(e["prompt_tokens"] for e in events),
            "output": sum(e["completion_tokens"] for e in events),
        },
        "by_endpoint": [
            {
                "endpoint": name,
                "requests": len(items),
                "errors": sum(1 for i in items if i["status"] != 200),
                "mean_latency_ms": _round(sum(i["latency_ms"] for i in items) / len(items)),
                "p95_latency_ms": _round(percentile([i["latency_ms"] for i in items], 95)),
                "mean_cost_usd": round(sum(i["estimated_cost_usd"] for i in items) / len(items), 6),
            }
            for name, items in sorted(by_endpoint.items())
        ],
        # Los últimos puntos, en orden cronológico, para dibujar la serie.
        "recent": [
            {"timestamp": e["timestamp"], "endpoint": e["endpoint"], "status": e["status"],
             "latency_ms": e["latency_ms"], "estimated_cost_usd": e["estimated_cost_usd"]}
            for e in events[-200:]
        ],
    }


def summary_for_window(window_minutes: int | None) -> dict[str, Any]:
    since = None
    if window_minutes:
        since = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)
    return summarize(read_events(since))
