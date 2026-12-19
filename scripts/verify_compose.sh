#!/usr/bin/env bash
# Ejecuta las cinco comprobaciones de docs/deployment-local.md contra el stack
# levantado con `docker compose up -d`, y sale con código distinto de cero si alguna falla.
#
#     docker compose up -d --build --wait
#     scripts/verify_compose.sh | tee docs/ejecucion-compose.txt
#
# Opciones:
#   --skip-estimate   no lanza la estimación (la comprobación 4 llama al LLM y cuesta unos céntimos)
#   --skip-restart    no hace down/up (la comprobación 5 reinicia todo el stack)
#
# Requisito: la comprobación 3 exige el puerto 8000 del host libre. Si tienes
# `uv run uvicorn` corriendo en local, el curl contestaría él y no el contenedor.

set -u
cd "$(dirname "$0")/.."

SKIP_ESTIMATE=false
SKIP_RESTART=false
for arg in "$@"; do
    case "$arg" in
        --skip-estimate) SKIP_ESTIMATE=true ;;
        --skip-restart) SKIP_RESTART=true ;;
        *) echo "opción desconocida: $arg" >&2; exit 2 ;;
    esac
done

PORT="${BUSINESS_BACKEND_PORT:-8501}"
DB_USER="${VECTOR_DB_USER:-estimator}"
DB_NAME="${VECTOR_DB_NAME:-estimator}"
SERVICES=(business-backend ai-service vector-db redis)
FAILS=0

pass() { echo "  [ OK ] $1"; }
fail() { echo "  [FALLA] $1"; FAILS=$((FAILS + 1)); }
skip() { echo "  [OMITIDA] $1"; }
title() { echo; echo "== $1"; }

health_of() {
    docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' \
        "$(docker compose ps -q "$1")" 2>/dev/null
}

count_rows() {
    docker compose exec -T vector-db psql -U "$DB_USER" -d "$DB_NAME" -tAc "SELECT count(*) FROM $1" 2>/dev/null | tr -d '[:space:]'
}

# Ejecuta Python dentro del contenedor del cliente, con su misma configuración y
# su token, que es exactamente la ruta que sigue la interfaz.
in_client() { docker compose exec -T business-backend python -; }

# Sin un compose válido (casi siempre: falta AI_SERVICE_TOKEN) todo lo demás
# fallaría con el mismo error repetido; mejor parar aquí y decirlo una vez.
if ! config_error="$(docker compose config --quiet 2>&1)"; then
    echo "No se puede evaluar docker-compose.yml:" >&2
    echo "$config_error" | sed 's/^/  /' >&2
    echo "Define AI_SERVICE_TOKEN en .env (o expórtalo) con el mismo valor con el que levantaste el stack." >&2
    exit 2
fi

# La comprobación 3 consiste en que nada conteste en localhost:8000. Si un proceso
# del host (por ejemplo un `uv run uvicorn`) ya escucha ahí, contestaría al curl y no
# habría forma de saber si responde el contenedor o ese proceso: el resultado sería
# inconcluyente, así que se para antes de gastar una llamada al LLM. Si en cambio es
# Compose quien publica el puerto, no se aborta: la comprobación 3 lo detecta y falla.
compose_publishes_8000="$(docker compose port ai-service 8000 2>/dev/null)"
if [ -z "$compose_publishes_8000" ] || [ "$compose_publishes_8000" = ":0" ]; then
    if command -v lsof >/dev/null 2>&1; then
        holder="$(lsof -nP -iTCP:8000 -sTCP:LISTEN 2>/dev/null | awk 'NR>1 {printf "%s (PID %s) ", $1, $2}')"
        if [ -n "$holder" ]; then
            echo "El puerto 8000 del host está ocupado por: $holder" >&2
            echo "La comprobación 3 (el servicio IA no es accesible desde el host) no sería concluyente." >&2
            echo "Detén ese proceso y vuelve a ejecutar el script." >&2
            exit 2
        fi
    fi
fi

echo "Verificación del despliegue local  ($(date '+%Y-%m-%d %H:%M:%S'))"

# -----------------------------------------------------------------------------
title "1. Los servicios están arriba y sanos"
docker compose ps --format 'table {{.Service}}\t{{.Status}}\t{{.Ports}}'
for svc in "${SERVICES[@]}"; do
    status="$(health_of "$svc")"
    if [ "$status" = "healthy" ]; then pass "$svc: healthy"; else fail "$svc: $status (se esperaba healthy)"; fi
done

# -----------------------------------------------------------------------------
title "2. El backend de negocio responde desde el host (puerto $PORT)"
code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://localhost:$PORT/")"
if [ "$code" = "200" ]; then pass "GET http://localhost:$PORT/ -> 200"; else fail "GET http://localhost:$PORT/ -> $code"; fi

# -----------------------------------------------------------------------------
title "3. El servicio IA NO es accesible desde el host, y sí desde la red interna"
if curl -s -o /dev/null --max-time 3 http://localhost:8000/health; then
    fail "http://localhost:8000/health responde: el servicio IA está expuesto al host (¿hay un 'ports:' en ai-service?)"
else
    pass "http://localhost:8000/health no responde desde el host (conexión rechazada)"
fi
published="$(docker compose port ai-service 8000 2>/dev/null)"
if [ -z "$published" ] || [ "$published" = ":0" ]; then pass "ai-service no publica ningún puerto en el host"; else fail "ai-service publica $published"; fi

in_client <<'PY'
import httpx
from app.service_token import service_headers

base = "http://ai-service:8000"
checks = [
    ("desde la red, /health por nombre de servicio (sin token)", httpx.get(f"{base}/health", timeout=10).status_code, {200}),
    ("sin X-Service-Token en una ruta protegida", httpx.post(f"{base}/search", json={}, timeout=10).status_code, {401}),
    ("con token incorrecto", httpx.post(f"{base}/search", json={}, headers={"X-Service-Token": "incorrecto"}, timeout=10).status_code, {401}),
    ("con el token correcto (422 = autenticado, payload vacío)", httpx.post(f"{base}/search", json={}, headers=service_headers(), timeout=10).status_code, {422}),
]
failed = False
for label, code, expected in checks:
    ok = code in expected
    failed = failed or not ok
    print(f"  [{' OK ' if ok else 'FALLA'}] {label} -> {code}")
raise SystemExit(1 if failed else 0)
PY
[ $? -eq 0 ] || FAILS=$((FAILS + 1))

# -----------------------------------------------------------------------------
title "4. Estimación de extremo a extremo (cliente -> servicio IA con token -> BBDD vectorial -> respuesta)"
if $SKIP_ESTIMATE; then
    skip "estimación omitida (--skip-estimate)"
else
    in_client <<'PY'
import httpx
from app.service_token import service_headers

query = "Real-time payment gateway with fraud detection and settlement reconciliation with the acquirer"
r = httpx.post("http://ai-service:8000/estimate/grounded", json={"query": query, "k": 5, "search_mode": "hybrid"},
               headers=service_headers(), timeout=180)
print(f"  POST /estimate/grounded -> {r.status_code}")
if r.status_code != 200:
    print(f"  [FALLA] {r.text[:300]}")
    raise SystemExit(1)
body = r.json()
lines = body["estimate"]["lines"]
grounded = [line for line in lines if line["grounded"]]
print(f"  fragmentos recuperados de la BBDD vectorial: {len(body['retrieved_chunks'])}")
print(f"  líneas de la estimación: {len(lines)} ({len(grounded)} con fuente)")
print(f"  horas afirmadas: {body['claimed_hours']}   horas verificadas: {body['verified_hours']}")
for line in lines[:6]:
    print(f"    - {line['component'][:48]:<48} {'con fuente' if line['grounded'] else 'sin fuente'}")
ok = bool(body["retrieved_chunks"]) and bool(lines)
print(f"  [{' OK ' if ok else 'FALLA'}] la respuesta trae fuentes recuperadas y líneas de estimación")
raise SystemExit(0 if ok else 1)
PY
    [ $? -eq 0 ] || FAILS=$((FAILS + 1))
fi

# -----------------------------------------------------------------------------
title "5. Los datos sobreviven a un reinicio completo (down + up)"
if $SKIP_RESTART; then
    skip "reinicio omitido (--skip-restart)"
else
    docs_before="$(count_rows documents)"; chunks_before="$(count_rows chunks)"
    echo "  antes:   documents=$docs_before  chunks=$chunks_before"
    docker compose down >/dev/null 2>&1
    docker compose up -d --wait --wait-timeout 300 >/dev/null 2>&1
    docs_after="$(count_rows documents)"; chunks_after="$(count_rows chunks)"
    echo "  después: documents=$docs_after  chunks=$chunks_after"
    if [ -n "$docs_before" ] && [ "$docs_before" != "0" ] && [ "$docs_before" = "$docs_after" ] && [ "$chunks_before" = "$chunks_after" ]; then
        pass "el corpus ingestado sigue ahí tras down + up"
    else
        fail "los datos no coinciden tras el reinicio (o la base estaba vacía)"
    fi
    for svc in "${SERVICES[@]}"; do
        status="$(health_of "$svc")"
        if [ "$status" = "healthy" ]; then pass "$svc vuelve a estar healthy sin pasos manuales"; else fail "$svc: $status tras el reinicio"; fi
    done
fi

# -----------------------------------------------------------------------------
echo
if [ "$FAILS" -eq 0 ]; then echo "RESULTADO: todas las comprobaciones pasan."; else echo "RESULTADO: $FAILS comprobación(es) fallan."; fi
exit "$FAILS"
