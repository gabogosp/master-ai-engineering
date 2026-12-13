"""Autenticación entre servicios: el token que el cliente debe presentar.

Estar dentro de la red interna de Docker no es una credencial. La red impide que
llegue el host, pero cualquier otro contenedor de esa red podría llamar al
servicio. El token compartido es lo que convierte "interno" en "autorizado".

Decisiones de diseño:

* **Middleware, no una dependencia por ruta.** Con `Depends(...)` solo quedan
  protegidas las rutas en las que alguien se acordó de ponerla; un middleware
  cubre toda la aplicación, incluidas las rutas que se añadan después.
* **ASGI puro, sin `BaseHTTPMiddleware`.** Este último envuelve el cuerpo de la
  respuesta y puede interferir con las respuestas en streaming. Aquí la respuesta
  del endpoint pasa sin tocarse; solo se interviene para rechazar.
* **`secrets.compare_digest`, nunca `==`.** La comparación normal corta en el
  primer byte distinto, y ese tiempo de respuesta filtra el prefijo del secreto.
* **Un token sin configurar apaga la protección.** Es deliberado: la capa envuelve
  la aplicación entera y, encendida por defecto, rompería los tests y cualquier
  `uv run uvicorn` local. En Docker no hay riesgo de olvido: el compose se niega a
  arrancar sin `AI_SERVICE_TOKEN`.
* **El valor del token no se escribe nunca en logs ni en respuestas.** Solo se
  registra si la cabecera faltaba o no coincidía.
"""

import secrets
from collections.abc import Callable

import structlog
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import settings

logger = structlog.get_logger(__name__)

SERVICE_TOKEN_HEADER = "X-Service-Token"
_HEADER_BYTES = SERVICE_TOKEN_HEADER.lower().encode()

# Rutas que se atienden sin token.
#
# `/health` es la importante: el HEALTHCHECK de Docker y el `depends_on:
# service_healthy` del compose la llaman, y ninguno puede llevar un secreto. Es
# segura de exentar porque es barata y no revela nada: no llama al LLM ni a la base
# de datos, solo dice si el proceso está vivo.
#
# La documentación interactiva queda abierta para poder consultar la API; las
# operaciones que describe siguen protegidas.
EXEMPT_PATHS = frozenset({"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})


def current_token() -> str | None:
    return settings.ai_service_token or None


def service_headers() -> dict[str, str]:
    """Cabeceras que un cliente (Streamlit, scripts) debe enviar al servicio IA.

    Vacío cuando no hay token configurado, para que funcione igual contra un
    servicio local que no lo exige."""
    token = current_token()
    return {SERVICE_TOKEN_HEADER: token} if token else {}


class ServiceTokenMiddleware:
    def __init__(self, app: ASGIApp, token_getter: Callable[[], str | None] = current_token) -> None:
        self.app = app
        # Se lee en cada petición y no al construir: así un cambio de configuración
        # (o un test) surte efecto sin reconstruir la aplicación.
        self._token_getter = token_getter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)  # lifespan
            return

        expected = self._token_getter()
        # El preflight de CORS no lleva cabeceras propias: exigirle el token
        # rompería al navegador antes de que envíe la petición real.
        if not expected or scope.get("method") == "OPTIONS" or scope["path"] in EXEMPT_PATHS:
            await self.app(scope, receive, send)
            return

        provided = dict(scope["headers"]).get(_HEADER_BYTES)
        # Se comparan bytes: `compare_digest` con `str` falla ante caracteres no ASCII.
        if provided is not None and secrets.compare_digest(provided, expected.encode()):
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        logger.warning(
            "service_token_rejected",
            path=scope["path"],
            method=scope.get("method"),
            reason="missing" if provided is None else "mismatch",
            client=client[0] if client else None,
        )
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        response = JSONResponse(
            status_code=401,
            content={
                "detail": {
                    "reason": "invalid_service_token",
                    "message": f"Falta la cabecera {SERVICE_TOKEN_HEADER} o no es válida.",
                }
            },
            headers={"WWW-Authenticate": SERVICE_TOKEN_HEADER},
        )
        await response(scope, receive, send)
