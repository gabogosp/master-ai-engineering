from typing import Annotated

from fastapi import APIRouter, Query

from app.metrics_store import summary_for_window

router = APIRouter(tags=["metrics"])


@router.get("/metrics/summary")
async def metrics_summary(
    window_minutes: Annotated[int | None, Query(ge=1, description="Solo los últimos N minutos; vacío = todo el histórico.")] = None,
) -> dict:
    """Resumen de las peticiones de estimación. Protegido por el token de servicio
    como el resto: no hay motivo para que sea público."""
    return summary_for_window(window_minutes)
