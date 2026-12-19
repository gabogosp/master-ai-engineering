#!/bin/sh
# Entrypoint de la imagen: aplica las migraciones pendientes y luego ejecuta el
# comando que se le haya pasado (el CMD del Dockerfile o el `command:` del compose).
#
# RUN_MIGRATIONS=false las omite. Hace falta cuando la misma imagen arranca otro
# proceso que no es dueño del esquema (el cliente Streamlit): solo el servicio IA
# migra, para no tener dos procesos aplicando migraciones a la vez.
#
# `exec "$@"` es imprescindible: sustituye este shell por el proceso del servidor,
# que pasa a ser el PID 1 y recibe directamente el SIGTERM de `docker stop`. Sin
# él, la señal llega al shell, la aplicación no se entera y el contenedor termina
# tras 10 segundos a la fuerza.
set -e

# La imagen activa REQUIRE_SERVICE_TOKEN: sin AI_SERVICE_TOKEN no se arranca. Se
# comprueba aquí, antes de migrar, para fallar rápido y sin tocar la base de datos;
# vale tanto para el servicio IA como para el cliente, que también necesita el token.
if [ "${REQUIRE_SERVICE_TOKEN:-false}" = "true" ] && [ -z "${AI_SERVICE_TOKEN:-}" ]; then
    echo "[entrypoint] ERROR: AI_SERVICE_TOKEN no está definido. Sin él el servicio aceptaría" >&2
    echo "[entrypoint] peticiones sin autenticar. Genera uno con: openssl rand -hex 32" >&2
    exit 1
fi

if [ "${RUN_MIGRATIONS:-true}" = "true" ]; then
    echo "[entrypoint] aplicando migraciones..."
    alembic upgrade head
    echo "[entrypoint] esquema al día."
else
    echo "[entrypoint] RUN_MIGRATIONS=false: se omiten las migraciones."
fi

exec "$@"
