# Imagen del proyecto (servicio IA y cliente Streamlit comparten imagen: lo que
# cambia entre ambos es el comando de arranque, que fija docker-compose.yml).
#
# Dos etapas. La primera instala las dependencias con uv; la segunda parte de una
# imagen limpia y solo recibe el entorno virtual ya construido. Así uv y las
# herramientas de build no viajan en la imagen final: pesa menos y expone menos.

# =============================================================================
# Etapa 1 -- builder
# =============================================================================
FROM python:3.13-slim AS builder

# Binario oficial de uv, con la versión fijada para que el build sea reproducible.
COPY --from=ghcr.io/astral-sh/uv:0.12.15 /uv /uvx /bin/

# copy: el venv se traslada a otra etapa, y los enlaces duros a la caché de uv
# no sobrevivirían a ese traslado.
# never: se usa el Python de la imagen, no uno descargado por uv.
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Primero solo los manifiestos: Docker cachea esta capa y un cambio en app/ no
# reinstala las dependencias. --frozen falla si uv.lock y pyproject.toml no
# coinciden, de modo que la imagen lleva exactamente lo que el lock fija.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# =============================================================================
# Etapa 2 -- runtime
# =============================================================================
FROM python:3.13-slim AS runtime

# Nunca como root: si alguien explota la aplicación, queda confinado a un
# usuario sin privilegios dentro del contenedor.
RUN groupadd --system appgroup && \
    useradd --system --gid appgroup --create-home appuser

WORKDIR /app

COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv

# La imagen es autocontenida: todo lo que necesita en ejecución va dentro, porque
# en un despliegue en la nube no hay carpeta del repo montada al lado.
#   alembic/ + alembic.ini  -> el entrypoint aplica las migraciones
#   pyproject.toml          -> alembic lo usa (prepend_sys_path) y pytest/ruff su config
#   scripts/ y data/        -> ingesta del corpus y ejecutores de las trazas
#   evals/                  -> las transcripciones de ejemplo que lee Streamlit
COPY --chown=appuser:appgroup app/ /app/app/
COPY --chown=appuser:appgroup alembic/ /app/alembic/
COPY --chown=appuser:appgroup scripts/ /app/scripts/
COPY --chown=appuser:appgroup data/ /app/data/
COPY --chown=appuser:appgroup evals/ /app/evals/
COPY --chown=appuser:appgroup alembic.ini pyproject.toml streamlit_app.py /app/
COPY --chown=appuser:appgroup --chmod=755 docker-entrypoint.sh /app/docker-entrypoint.sh

# El venv primero en el PATH: `python` y `uvicorn` resuelven a los del venv, sin
# necesidad de `uv run` (que intentaría sincronizar dependencias al arrancar).
# Logs sin búfer, para verlos al instante en `docker compose logs`.
# REQUIRE_SERVICE_TOKEN: la imagen no arranca sin token de servicio, ni siquiera con
# un `docker run` suelto fuera de Compose (ver docker-entrypoint.sh).
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    REQUIRE_SERVICE_TOKEN=true

# Directorio de la caché de modelos de Hugging Face, creado ya con su dueño. Al
# montar un volumen con nombre encima, Docker copia el dueño de este directorio al
# volumen en el primer arranque; sin él, el volumen nacería como root y appuser no
# podría guardar el modelo del reranker.
RUN mkdir -p /home/appuser/.cache/huggingface && \
    chown -R appuser:appgroup /home/appuser/.cache

# Métricas por petición del servicio IA (JSON Lines). Mismo motivo: creado ya con su
# dueño para que el volumen con nombre que se monta encima sea escribible por appuser.
RUN mkdir -p /var/lib/estimator/metrics && chown -R appuser:appgroup /var/lib/estimator

USER appuser

EXPOSE 8000

# Comprueba /health, que no llama al LLM ni toca la base de datos: solo dice si
# el proceso está vivo. Se usa la librería estándar porque la imagen slim no trae
# curl. start-period da margen al arranque (migraciones incluidas) antes de que
# los fallos cuenten.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"]

# Las migraciones van en el entrypoint y no en el `command:` del compose, para que
# un `docker run` suelto o un servicio en la nube lleguen igualmente a un esquema
# migrado.
ENTRYPOINT ["/app/docker-entrypoint.sh"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
