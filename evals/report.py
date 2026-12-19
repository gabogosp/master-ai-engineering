"""Agregación de una ejecución del conjunto de referencia en las métricas que
resumen el estado del sistema.

Cada caso ya tiene su pasa/falla (en `evals/metrics.py`); aquí se reduce a cuatro
números que se pueden comparar entre ejecuciones y detectar una regresión:

* `within_range_rate`: fracción de estimaciones cuyo coste y duración caen en el
  rango aceptable. Es la tasa de acierto.
* `mean_absolute_error_eur`: cuánto se desvía el coste del centro del rango. El
  acierto dice si falla; esto dice cuánto.
* `abstention_correct`: si el sistema se negó a estimar en los casos sin base.
  Es una señal de seguridad, no de precisión.
* latencia media y p95.

El "valor esperado" de una estimación es el punto medio de su rango aceptable: el
conjunto de referencia define intervalos, no cifras exactas, porque una estimación
no es un número sino un intervalo razonable.
"""

from typing import Any

from app.metrics_store import percentile


def expected_midpoint(row: dict[str, Any]) -> float | None:
    rng = row.get("expected_cost_range_eur")
    return (rng[0] + rng[1]) / 2 if rng else None


def summarize_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """`rows` son las filas de `evals/run.py`; las que fallaron con un error de
    ejecución (sin `metrics`) cuentan como fallo, no se descartan: un caso que
    revienta es una regresión, no un dato que falta."""
    errored = [r for r in rows if "error" in r]
    measured = [r for r in rows if "error" not in r]

    abstention = [r for r in rows if r.get("expected_out_of_scope")]
    estimation = [r for r in rows if not r.get("expected_out_of_scope")]

    in_range = [r for r in estimation if r.get("within_range")]
    errors = []
    for r in estimation:
        mid = expected_midpoint(r)
        if mid is not None and r.get("total_cost_eur") is not None:
            errors.append(abs(r["total_cost_eur"] - mid))

    latencies = [r["latency_ms"] for r in measured]
    return {
        "cases": len(rows),
        "cases_passing": sum(1 for r in rows if r.get("passed")),
        "execution_errors": len(errored),
        "estimation_cases": len(estimation),
        "within_range_rate": len(in_range) / len(estimation) if estimation else None,
        "mean_absolute_error_eur": round(sum(errors) / len(errors), 1) if errors else None,
        "abstention_cases": len(abstention),
        "abstention_correct": all(r.get("abstained") for r in abstention) if abstention else None,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "p95_latency_ms": percentile(latencies, 95),
    }


def compare(previous: dict[str, Any], current: dict[str, Any], tolerance: float = 0.1) -> list[str]:
    """Regresiones entre dos informes. La tasa de acierto cae más que `tolerance`,
    la abstención deja de ser correcta, o aparecen errores de ejecución nuevos.
    La latencia no se compara aquí: depende de la máquina y de la red, y una alarma
    por ruido enseña a ignorar las alarmas."""
    problems: list[str] = []
    p, c = previous.get("within_range_rate"), current.get("within_range_rate")
    if p is not None and c is not None and c < p - tolerance:
        problems.append(f"within_range_rate baja de {p:.2f} a {c:.2f}")
    if previous.get("abstention_correct") and current.get("abstention_correct") is False:
        problems.append("abstention_correct pasa de True a False")
    if current.get("execution_errors", 0) > previous.get("execution_errors", 0):
        problems.append("hay más casos que revientan al ejecutarse")
    return problems
