import logging

import structlog
from fastapi import FastAPI

from app.config import settings
from app.agent.router import router as agent_router
from app.embedding_pipeline.router import router as embeddings_router
from app.graph.observability import configure_observability
from app.graph.router import router as graph_router
from app.graph.runtime import lifespan
from app.grounded_estimation.router import router as grounded_estimation_router
from app.logging_config import configure_logging
from app.multiagent.router import router as multiagent_router
from app.routers import estimations, sessions
from app.service_token import ServiceTokenMiddleware

# Las librerías de terceros (uvicorn, httpx...) siguen en logging estándar,
# limitadas a WARNING porque en DEBUG pueden imprimir mucho, incluido el
# contenido de las peticiones. Nuestro propio código usa structlog.
logging.basicConfig(level=logging.WARNING)
configure_logging(settings.app_env, settings.log_level)

app = FastAPI(
    title="Estimador CAG",
    description=(
        "API que genera estimaciones de software a partir de la transcripción de una "
        "reunión con un cliente. Usa arquitectura CAG: ejemplos de estimaciones previas "
        "se inyectan directamente en el prompt del LLM."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# Protege toda la aplicación, no ruta por ruta (ver app/service_token.py).
app.add_middleware(ServiceTokenMiddleware)
if not settings.ai_service_token:
    structlog.get_logger(__name__).warning(
        "service_token_disabled",
        detail="AI_SERVICE_TOKEN no está definido: el servicio acepta peticiones sin autenticar.",
    )

app.include_router(estimations.router, prefix="/api/v1")
app.include_router(sessions.router, prefix="/api/v1")
app.include_router(embeddings_router)
app.include_router(grounded_estimation_router)
app.include_router(agent_router)
app.include_router(graph_router)
app.include_router(multiagent_router)
configure_observability(app)


@app.get("/health", tags=["health"])
async def health() -> dict:
    return {
        "status": "ok",
        "environment": settings.app_env,
        "provider": settings.llm_provider,
        "model": settings.llm_model,
    }
