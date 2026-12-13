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

if [ "${RUN_MIGRATIONS:-true}" = "true" ]; then
    echo "[entrypoint] aplicando migraciones..."
    alembic upgrade head
    echo "[entrypoint] esquema al día."
else
    echo "[entrypoint] RUN_MIGRATIONS=false: se omiten las migraciones."
fi

exec "$@"
