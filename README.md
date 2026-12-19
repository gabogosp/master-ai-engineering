# Estimador CAG

Servicio de IA (FastAPI) que genera estimaciones de software con un LLM, más un cliente web (Streamlit). Soporta dos modos: un formulario tipado de un solo turno, y una conversación multi-turno con memoria de sesión, adjuntos (PDF/Word), compresión de historial (anclas + resumen), tier dinámico de audiencia, y una variante Actor-Critic-Boss con auto-revisión.

Arquitectura:

```
Streamlit (formulario + conversación)
        │  HTTP (bloqueante, salida estructurada)
        ▼
FastAPI ── Guardrails (input/output) ── Jinja2 (prompts versionados)
        │
        ├── Instructor + LiteLLM Router (fallback openai↔anthropic, salida validada con Pydantic)
        │     └── grupo auxiliar barato (summarizer, anclas-llm, Critic)
        ├── Compresión de historial (anclas heurísticas + resumen acumulativo) + tier dinámico
        ├── Actor-Critic-Boss opcional (auditoría independiente + máquina de estados)
        ├── Redis (cache exact-match)
        ├── Redis Stack / redisvl (cache semántica: embeddings + similitud de coseno)
        └── structlog (logging estructurado)
```

Usa arquitectura **CAG (Cache-Augmented Generation)**: un conjunto de estimaciones previas se inyecta como contexto estático (few-shot) directamente en el prompt de cada petición, vía templates Jinja2 versionados (`app/prompts/estimation/`). No hay base de datos vectorial para *conocimiento* (no es RAG) — el único uso de similitud vectorial en el sistema es la **cache semántica** (ver más abajo), que decide si reutilizar una respuesta ya generada, no qué contexto inyectar en el prompt.

## Requisitos

- Python 3.13 o superior
- [uv](https://docs.astral.sh/uv/)
- Docker (para levantar Redis Stack)
- Una API key de OpenAI y/o de Anthropic — **OpenAI es necesaria siempre** aunque el proveedor primario del LLM sea Anthropic: la moderación de input y los embeddings de la cache semántica son llamadas a la API de OpenAI, independientes de qué proveedor genera la estimación.

## Instalación

```bash
uv sync
cp .env.example .env
```

Después edita `.env` y rellena los valores (ver la siguiente sección).

## Configuración

Las variables se leen del archivo `.env`. Cualquier variable que falte usa su valor por defecto.

| Variable | Descripción | Por defecto |
|---|---|---|
| `OPENAI_API_KEY` | API key de OpenAI (LLM, moderación y embeddings) | sin valor |
| `ANTHROPIC_API_KEY` | API key de Anthropic | sin valor |
| `LLM_PROVIDER` | Proveedor primario: `openai` o `anthropic` | `openai` |
| `LLM_MODEL` | Modelo del proveedor primario | `gpt-4o-mini` |
| `APP_ENV` | Entorno de ejecución (`development` → logs en consola, `production` → logs en JSON) | `development` |
| `LOG_LEVEL` | Nivel de logging | `DEBUG` |
| `REDIS_URL` | Conexión a Redis (cache exact-match y semántica) | `redis://localhost:6379/0` |
| `CACHE_TTL_SECONDS` | TTL de las entradas en cache exact-match | `86400` (24h) |
| `BACKEND_URL` | URL del servicio IA que consume el cliente Streamlit | `http://localhost:8000` |
| `AI_SERVICE_TOKEN` | Secreto compartido cliente → servicio IA (cabecera `X-Service-Token`). Vacío desactiva la comprobación (solo desarrollo local); Docker lo exige | sin valor |
| `REQUIRE_SERVICE_TOKEN` | Si es `true`, el servicio se niega a arrancar sin `AI_SERVICE_TOKEN`. La imagen de Docker la activa; en local queda desactivada | `false` |
| `METRICS_LOG_PATH` | Fichero (JSON Lines) donde se anotan latencia, tokens, coste y estado de cada estimación; lo lee la pestaña Monitor. En Docker apunta al volumen `metrics_data` | `data/metrics/requests.jsonl` |
| `BUSINESS_BACKEND_PORT` | Puerto del host donde Docker publica el cliente Streamlit | `8501` |
| `MAX_CONVERSATION_TURNS` | Ventana deslizante del historial conversacional | `6` |
| `MAX_ATTACHMENT_CHARS` | Tope duro de caracteres por adjunto extraído | `60000` |
| `EMBEDDING_MODEL` | Modelo de embeddings para la cache semántica | `text-embedding-3-small` |
| `SEMANTIC_CACHE_THRESHOLD` | Similitud de coseno mínima para servir un hit (0–1) | `0.85` |
| `SEMANTIC_CACHE_TTL_SECONDS` | TTL de las entradas en cache semántica | `86400` (24h) |
| `SEMANTIC_CACHE_LOG_ONLY` | Si es `true`, solo loguea el score sin servir hits (para calibrar el threshold) | `false` |
| `ANCHOR_DETECTION_MODE` | Detector de anclas: `heuristic` (regex) o `llm` (clasificador vía Instructor) | `heuristic` |
| `COMPRESSION_MODEL` | Modelo barato (siempre OpenAI) para summarizer, Critic y anclas en modo `llm` | `gpt-4o-mini` |
| `BOSS_MAX_ITERATIONS` | Tope de iteraciones actor+critic en el flujo Actor-Critic-Boss | `3` |
| `GRAPH_MODEL` | Modelo de los tres pasos con LLM del grafo de estimación | `gpt-5-mini` |
| `GRAPH_REASONING_EFFORT` | Esfuerzo de razonamiento de esos pasos (`minimal`, `low`, `medium`, `high`) | `low` |
| `GRAPH_MATCHES_PER_COMPONENT` | Referencias candidatas que se conservan por componente | `4` |
| `MULTIAGENT_ROUTER` | Cómo decide el supervisor el siguiente agente: `llm` o `rules` (sin llamar al modelo) | `llm` |
| `MULTIAGENT_ROUTER_MODEL` | Modelo del supervisor | `gpt-5-mini` |
| `MULTIAGENT_MAX_STEPS` | Tope de decisiones del supervisor por ejecución | `8` |
| `MULTIAGENT_CONFIDENCE_THRESHOLD` | Por debajo de esta confianza la ejecución se pausa para revisión humana | `0.6` |
| `MULTIAGENT_MAX_UNBUDGETED` | Componentes sin referencia que se toleran antes de pausar | `0` |
| `MULTIAGENT_PRIVILEGE_STRICT` | Si es `true`, una llamada a una herramienta fuera del privilegio lanza error en lugar de registrarse | `false` |
| `LOGFIRE_TOKEN` | Si se define, las trazas se envían también a Logfire; sin él todo queda local | sin valor |

Con **una sola** API key de LLM configurada, el servicio funciona sin fallback. Con las dos, si el proveedor primario falla (rate limit, error 5xx, timeout), el [Router de LiteLLM](https://docs.litellm.ai/) reintenta automáticamente con el otro proveedor — incluso en las llamadas de salida estructurada (ver más abajo).

El archivo `.env` contiene secretos y está en el `.gitignore`. No lo subas al repositorio.

## Ejecución

Se necesitan **tres procesos** corriendo en paralelo (en desarrollo, en terminales separadas):

**1. Redis Stack y Postgres** (cachés y pgvector). Con el override de desarrollo se publican en `localhost:6379` y `localhost:5433`:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d redis vector-db
```

Usa `redis/redis-stack-server`, no el `redis:7-alpine` vanilla — la cache semántica necesita el módulo RediSearch que solo trae la imagen Stack.

**2. Servicio IA (FastAPI)** — arráncalo desde la raíz del proyecto, porque el `.env` se lee desde la carpeta actual:

```bash
uv run uvicorn app.main:app --reload
```

La documentación interactiva (Swagger) queda en http://localhost:8000/docs.

Si `AI_SERVICE_TOKEN` está definido en `.env`, el servicio exige la cabecera `X-Service-Token` en todo salvo `/health` y `/docs`. Streamlit y los scripts la envían solos; los ejemplos de `curl` de este documento la omiten, así que con el token activo hay que añadir `-H "X-Service-Token: $AI_SERVICE_TOKEN"`.

**Alternativa containerizada (recomendada para reproducir el sistema):** `docker compose up --build` levanta el cliente, el servicio IA, Postgres/pgvector y Redis en un solo paso, con el servicio IA accesible solo desde la red interna. Ver [docs/deployment-local.md](docs/deployment-local.md), que incluye las cinco comprobaciones y `scripts/verify_compose.sh`.

**3. Cliente web (Streamlit)** — es un cliente HTTP real del servicio IA (necesita el paso anterior corriendo):

```bash
uv run streamlit run streamlit_app.py
```

La aplicación se abre en http://localhost:8501.

## Guardrails

Corren en `app/guardrails/`, antes (input) y después (output) de la llamada al LLM, en los dos endpoints de estimación.

**Input** (`app/guardrails/input.py`, función `check_input`) — tres capas, cualquiera lanza `InputGuardrailViolation` → `400`:

1. **Moderación** (OpenAI Moderation API): odio, violencia, contenido sexual, etc. Se salta sola si no hay `OPENAI_API_KEY`.
2. **Prompt-injection** (heurística por regex): patrones como "ignora las instrucciones anteriores", tags `<system>`, "ahora sos...".
3. **PII** (heurística por regex): emails, IBAN, teléfonos. A propósito no exhaustiva — es una demostración del *patrón*, no un redactor grado-compliance.

**Output** (`app/guardrails/output.py`, función `enforce_scope_response`) — un *filtro*, nunca lanza: si el LLM devolvió `confidence_pct < 30` sin marcar `"Out of scope:"` al inicio del `summary` (la primera línea de defensa es el `model_validator` del schema, que ya fuerza esto reintentando contra el modelo — este filtro cubre el borde que se le pueda escapar), reescribe la respuesta a una estimación placeholder de una sola fase en vez de devolver algo inconsistente.

## Salida estructurada (Instructor)

`/api/v1/estimate` y `/api/v1/sessions/{id}/estimate` ya **no** devuelven texto libre: el LLM responde con un `EstimationResult` (Pydantic) validado por [Instructor](https://python.useinstructor.com/) — summary, `confidence_pct`, lista de `phases` (cada una con `name`/`duration_weeks`/`cost_eur`/`summary`) y los totales (`total_duration_weeks`/`total_cost_eur`).

Dos `model_validator` de `EstimationResult` (`app/schemas.py`) son las reglas de negocio que el LLM no puede romper — si fallan, Instructor **reintenta automáticamente contra el modelo** (hasta `max_retries=6`) mandándole el error de validación como feedback, en vez de devolver cualquier cosa:

- `total_cost_eur` debe ser exactamente la suma de `phase.cost_eur` de todas las fases.
- Si `confidence_pct < 30`, el `summary` debe empezar con `"Out of scope:"`.

El cliente Instructor envuelve `Router.acompletion` de LiteLLM (no `litellm.completion` directo) — las llamadas con salida estructurada también se benefician del fallback openai↔anthropic, no lo pierden.

> **Limitación conocida:** la aritmética de fases/totales no siempre converge en los 6 reintentos (el modelo recalcula los números distinto en cada intento y a veces no los hace cuadrar a tiempo → `502`), y la calibración de `confidence_pct` todavía es más conservadora de lo esperado en descripciones breves pero razonables (tiende a sub-estimar la confianza y declarar `"Out of scope:"` con más frecuencia de la deseada, a pesar de los ejemplos few-shot y las instrucciones explícitas en `system.j2` calibrando lo contrario). Verificado contra la API real de `gpt-4o-mini`, no es un artefacto de los mocks. Queda documentado para una próxima iteración de calibración de prompt en vez de bloquear el resto del trabajo. El framework de evals (ver más abajo) le pone un número encima: 4-5 de los fallos en una corrida de 16 casos son exactamente este bug agotando reintentos.

Y por esto mismo **se eliminó el streaming** (`/estimate/stream` y `/sessions/{id}/estimate/stream` ya no existen): Instructor necesita el objeto completo para poder validarlo contra el schema — no hay "chunk parcial válido" de un JSON estructurado a medio generar, así que no hay nada que transmitir token a token. Las dos pestañas de Streamlit son bloqueantes con un `st.spinner`.

## Cache semántica

Capa de cache adicional sobre la exact-match, solo en `/api/v1/estimate` (el endpoint de formulario — no en el conversacional, donde la respuesta correcta depende de todo el historial previo, no solo del texto del turno actual).

Dos pedidos se consideran "el mismo" cuando:

1. Su **bucket** (`prompt_version:project_type:detail_level:output_format`) coincide exacto — dos pedidos con distinto formulario nunca comparten cache aunque la descripción sea idéntica, porque el prompt renderizado (y por tanto la estimación esperada) es distinto.
2. La similitud de coseno entre los embeddings (`text-embedding-3-small`) de la descripción es `>= SEMANTIC_CACHE_THRESHOLD` (0.85 por defecto).

Implementada en `app/services/semantic_cache.py` con [redisvl](https://docs.redisvl.com/) (`AsyncSearchIndex`) sobre Redis Stack. Se degrada sola a "sin cache" si falta `OPENAI_API_KEY` o si Redis no tiene el módulo RediSearch — nunca rompe el endpoint. `EstimationResponse.cached` refleja la realidad: `true` tanto en un hit exact-match como en uno semántico, `false` cuando se llamó al LLM.

## Endpoints

### `GET /health`

Devuelve el estado del servicio, el entorno, el proveedor y el modelo activos.

### `POST /api/v1/estimate`

Recibe una descripción estructurada del proyecto y devuelve la estimación completa (bloqueante, salida estructurada). Acepta `?prompt_version=v1|v2` como query param opcional (default `v1`).

```bash
curl -X POST "http://localhost:8000/api/v1/estimate?prompt_version=v1" \
  -H "Content-Type: application/json" \
  -d '{
    "description": "El cliente necesita una landing page con formulario de contacto. Plazo de 2 semanas. El diseño ya existe en Figma.",
    "project_type": "web_saas",
    "detail_level": "medium",
    "output_format": "phases_table"
  }'
```

Campos de `EstimationRequest`:

| Campo | Tipo | Descripción |
|---|---|---|
| `description` | string (20–2000 caracteres) | Descripción del proyecto |
| `project_type` | enum | `mobile_app` \| `web_saas` \| `internal_tool` \| `data_pipeline` |
| `detail_level` | enum | `summary` \| `medium` \| `detailed` |
| `output_format` | enum | `phases_table` \| `line_items` \| `narrative` |
| `reference_projects` | lista opcional | Proyectos pasados similares (`name`, `description`, `hours`), como calibración |

Respuesta (`EstimationResponse`):

```json
{
  "result": {
    "summary": "Proyecto bien acotado: landing page de una sola sección...",
    "confidence_pct": 78,
    "phases": [
      {"name": "Diseño", "duration_weeks": 1, "cost_eur": 800, "summary": "Adaptar el diseño de Figma a componentes web."},
      {"name": "Implementación", "duration_weeks": 1, "cost_eur": 1200, "summary": "Maquetado, formulario de contacto y envío de email."}
    ],
    "total_duration_weeks": 2,
    "total_cost_eur": 2000
  },
  "prompt_version": "v1",
  "model": "gpt-4o-mini-2024-07-18",
  "provider": "openai",
  "input_tokens": 2100,
  "output_tokens": 180,
  "created_at": "2026-10-06T00:27:46.008932Z",
  "cached": false,
  "project_metadata": null,
  "history_turns": null
}
```

Códigos de error:

| Código | Causa |
|---|---|
| `400` | El input fue bloqueado por un guardrail (moderación, prompt-injection o PII detectada). |
| `422` | El body no cumple la validación, o `prompt_version` no existe. |
| `500` | El servicio está mal configurado: falta la API key del proveedor elegido. |
| `502` | El proveedor de LLM falló, o Instructor agotó los reintentos sin lograr una respuesta que pase los `model_validator`. |
| `503` | El proveedor limita las peticiones o la cuenta no tiene saldo. |

El detalle de cada error queda en el log del servidor (structlog) y no se envía al cliente.

## Prompts versionados

Los prompts viven como archivos Jinja2, no como strings en el código:

```
app/prompts/
├── loader.py                    # render_estimation_prompt(request, version="v1"), render_session_prompt(...)
└── estimation/
    ├── v1/
    │   ├── system.j2             # rol, reglas, output_schema, bloques condicionales por output_format/detail_level
    │   ├── user.j2                # envuelve la descripción + reference_projects opcionales
    │   ├── session_user.j2        # envuelve el transcript del turno (flujo conversacional)
    │   └── examples.j2            # few-shot examples, incluido con {% include %}
    └── v2/                        # variación deliberada de tono, misma estructura
        ├── system.j2
        ├── user.j2
        ├── session_user.j2
        └── examples.j2
```

Agregar una versión nueva (`v3/`) no requiere tocar el resto del código: el loader arma un `Environment` de Jinja2 por versión (cacheado), y el endpoint la selecciona con `?prompt_version=v3`. Cada render queda registrado en el log (`prompt_rendered`) con la versión usada y un hash del contenido, para poder auditar en producción qué prompt exacto generó cada estimación.

![Formulario del Estimador con una estimación estructurada (fases, totales y confianza) e información de observabilidad en la sidebar](docs/streamlit-form.png)

## Interfaz Web (Streamlit)

`streamlit_app.py` es un **cliente HTTP** del servicio IA (no importa su código Python). Tiene seis pestañas, todas bloqueantes (ver nota sobre streaming más arriba):

**⚡ Estimación rápida**:
- Formulario tipado: descripción + `project_type`/`detail_level`/`output_format`/`prompt_version`, y una sección opcional para proyectos de referencia.
- `POST /api/v1/estimate` con un `st.spinner`; el resultado estructurado se renderiza como summary + una fila por fase + totales y confianza.
- Observabilidad en la sidebar: modelo, proveedor y tokens de la última llamada, y el system prompt exacto que se usó (renderizado localmente con el mismo loader, solo para inspección — la llamada real la resuelve el servidor).

**💬 Conversación**:
- Crea una sesión (`POST /sessions`) al cargar la página.
- Chat (`st.chat_input`) + subida de adjuntos (`st.file_uploader`, PDF/Word).
- `POST /sessions/{id}/estimate` con un `st.spinner`; cada turno del asistente se guarda y se re-renderiza igual que en "Estimación rápida" (summary + fases + totales).
- Panel expandible con el `project_metadata` actual y cuántos turnos hay en la ventana deslizante — útil para ver en vivo la separación entre memoria y historial.
- Botón "Nueva conversación" que crea una sesión nueva y resetea el estado local.

**🔎 Estimación con fuentes**:
- Formulario: descripción del proyecto, tipo de búsqueda (híbrida o solo vectorial), cantidad de fragmentos a recuperar (`k`) y reranking opcional.
- `POST /estimate/grounded` (ruta de primer nivel, no cuelga de `/api/v1`); ver la sección "Estimación con fuentes verificables".
- El resultado muestra el resumen, las horas verificadas, cuántas líneas están fundamentadas, tienen una cita inválida o no tienen datos suficientes, y una tabla con un componente por fila. Cada componente se abre para ver su evidencia citada junto al texto real del fragmento histórico. Una cita a un fragmento que no existe en lo recuperado se muestra como error.

**🤖 Agente de estimación**:
- Cuadro para pegar la transcripción de una reunión, un selector con dos transcripciones de ejemplo (simple y compleja), y selectores de modelo (`gpt-5` o `gpt-5-mini`) y de esfuerzo de razonamiento.
- `POST /estimate/agent` (ruta de primer nivel); ver la sección "Agente de estimación". El timeout del cliente es de 10 minutos, porque el agente encadena varias llamadas al modelo.
- El resultado muestra el resumen, el total de horas, las iteraciones y búsquedas, una tabla con un componente por fila (horas, referencias y si tiene o no referencia), los supuestos y la traza paso a paso: cada paso se abre para ver su razonamiento, su acción y su observación. Avisa si el agente alcanzó el tope de iteraciones o si las horas finales no coinciden con su último cálculo.

**🕸️ Grafo de estimación**:
- Cuadro para pegar la transcripción, un selector con tres transcripciones de ejemplo y el diagrama del grafo.
- `POST /estimate/graph` (ruta de primer nivel); ver la sección "Grafo de estimación". El resultado muestra el estado final (validada o a revisión), el total, el diagrama con el nodo final alcanzado resaltado, la tabla de componentes con sus referencias, los problemas de la validación y los supuestos.
- Un formulario consulta el estado guardado en Postgres de una ejecución por su identificador (`GET /estimate/graph/{id}`), prellenado con el de la última ejecución.

**👥 Agentes y revisión humana**:
- Cuadro para pegar la transcripción, un selector con un caso límite sin precedente (se espera una pausa) y dos ejemplos más, y el diagrama del supervisor con sus agentes.
- `POST /estimate/agents` (ruta de primer nivel); ver la sección "Estimación multiagente". El resultado muestra el estado, la confianza, la tabla de componentes, las decisiones del supervisor (quién decidió y por qué), la auditoría de acciones y las llamadas a herramientas fuera del privilegio declarado.
- Si la ejecución queda en pausa se muestran sus motivos y un formulario para aprobar, ajustar las horas de los componentes o rechazar; al enviarlo se reanuda desde el punto guardado en Postgres (`POST /estimate/agents/{id}/resume`). Otro formulario recupera una ejecución por su identificador (`GET /estimate/agents/{id}`).

## Conversación multi-turno con memoria

El estimador también soporta un flujo **conversacional** con memoria de sesión — el contexto del proyecto se preserva entre turnos sin reenviar todo el historial crudo cada vez.

### `POST /api/v1/sessions`

Crea una sesión vacía y devuelve `{"session_id": "<uuid4>"}`. Las sesiones viven en un diccionario en memoria del proceso — sin base de datos ni Redis. Se pierden al reiniciar el servicio; es una volatilidad aceptada a propósito en esta fase (ver docstring de `SessionStore` en `app/sessions.py`).

### `POST /api/v1/sessions/{session_id}/estimate`

`multipart/form-data`:

| Campo | Tipo | Descripción |
|---|---|---|
| `transcript` | string | Lo nuevo que aporta este turno (no todo el historial — eso lo gestiona el servidor) |
| `attachments` | archivos (opcional) | PDFs o `.docx` con especificaciones adicionales |
| `project_type`, `detail_level`, `output_format` | opcionales | Mismo control de formato que el formulario de un solo turno. El cliente Streamlit no los manda (la pestaña Conversación es intencionalmente texto libre); el runner de evals sí, para poder fijar el estilo esperado por cada caso dorado. |
| `tier` | opcional (`executive`\|`pm`\|`developer`\|`default`) | Override explícito del tier de audiencia — si no se manda, se deriva solo (ver más abajo). |

### `POST /api/v1/sessions/{session_id}/estimate-acb`

Variante **Actor-Critic-Boss** del endpoint anterior: mismo contrato de entrada, pero un auditor independiente (Critic) revisa cada borrador antes de aceptarlo. La respuesta es un `ACBResponse` (mismos campos que `EstimationResponse` + `acb`, la traza de iteración). Ver la sección Actor-Critic-Boss más abajo.

```bash
SID=$(curl -s -X POST http://localhost:8000/api/v1/sessions | python3 -c "import sys,json;print(json.load(sys.stdin)['session_id'])")

curl -X POST "http://localhost:8000/api/v1/sessions/$SID/estimate" \
  -F "transcript=El cliente es una clínica veterinaria y quiere un sistema de turnos."
```

La respuesta es el mismo `EstimationResponse` del endpoint de formulario, con dos campos extra que solo este endpoint completa: `project_metadata` y `history_turns`.

### Decisión: adjuntos — Camino B (extracción local)

Se eligió **extracción local** (`pypdf` para PDF, `python-docx` para Word) en vez de subir el archivo directo a la Files API de un proveedor (Camino A). Razón: el wrapper de LLM (`llm_service.py`) es agnóstico de proveedor — el Router de LiteLLM hace fallback automático entre OpenAI y Anthropic. Atar un adjunto a la Files API de un proveedor específico rompería esa propiedad justo para las peticiones con adjuntos. Extraer el texto localmente (`app/attachments.py`) mantiene el fallback intacto en todos los casos. El texto de cada adjunto se concatena al transcript con un separador `--- attachment: <filename> ---`, y el guardrail de input corre sobre el transcript YA CON los adjuntos concatenados — un PDF también puede traer PII o un intento de prompt-injection.

**Tope duro por adjunto** (`MAX_ATTACHMENT_CHARS`, 60.000 caracteres por defecto): protege la ventana de contexto de un PDF enorme. Si el texto extraído lo supera, se corta (`text[:max_chars]`) y queda un log `attachment_truncated` con el tamaño original y el que quedó. Es un corte simple a propósito; partir el adjunto en fragmentos relevantes en lugar de truncarlo queda como mejora futura.

### Decisión: extracción de `project_metadata` — LLM extractor

Después de cada turno, una **segunda llamada al LLM** (prompt propio en `app/prompts/metadata_extraction/v1/`, en texto libre — no pasa por Instructor) extrae en JSON qué se aprendió del turno, y se fusiona sobre lo que ya se sabía (`ProjectMetadata.merge`, en `app/sessions.py`). Se eligió esto en vez de una heurística con regex porque el texto es libre y en español, con redacción variable turno a turno. Si el LLM devuelve algo que no parsea como JSON, se degrada a **no actualizar nada** en vez de romper la petición.

### `project_metadata` separado del historial

`project_metadata` (hechos conocidos: nombre del proyecto, equipo asumido, tecnologías, alcance) vive **aparte** del historial de mensajes (`ConversationHistory`). El historial es "qué se dijo"; el metadata es "qué sabemos". Se inyecta en el `<project_metadata>` del `system.j2` **regenerado en cada turno** — nunca queda desactualizado, y no ocupa espacio en la ventana deslizante del historial.

![Conversación de tres turnos con el panel de project_metadata visible, mostrando cómo la estimación se ajusta al cambiar el alcance (8 semanas/19.500 EUR → 10 semanas/25.500 EUR) y se mantiene estable en el turno de confirmación](docs/streamlit-conversacion.png)

### Ventana deslizante del historial

`ConversationHistory` guarda pares user+assistant y, al armar `to_messages_list()`, conserva solo los últimos `MAX_CONVERSATION_TURNS` (6 por defecto, configurable). El system prompt no vive en el historial — se regenera fresco cada vez a partir del `project_metadata` actual, así que siempre viaja aunque los turnos más viejos se descarten. Cada turno del asistente se guarda como el JSON del `EstimationResult` (no como prosa) — así un turno futuro ve exactamente qué fases y totales propuso el modelo y puede corregirlos con precisión en vez de tener que re-derivarlos de texto libre.

## Compresión de historial: anclas + resumen acumulativo

Cuando la ventana deslizante supera el tope (`MAX_CONVERSATION_TURNS * 2` mensajes), `app.compression.policy.apply_compression` corre después de cada turno y decide, par por par, qué hacer con lo que se evicta:

- **Anclas** (`app/compression/anchors.py`): un detector heurístico (regex sobre frases clave — NDA, alcance congelado, presupuesto cerrado, compliance, deadline duro) marca el turno completo como ancla. Las anclas **nunca se evictan** — viajan palabra por palabra en cada llamada futura. Hay un modo `"llm"` opcional (`ANCHOR_DETECTION_MODE=llm`, clasificador binario vía Instructor) para cuando el regex no alcanza, a costo de una llamada extra por turno.
- **Resumen acumulativo** (`app/compression/summarizer.py`): los turnos no-ancla que se evictan se funden en un único resumen rolling (una llamada LLM, no una cadena) que reemplaza al resumen anterior. Si falla, se conserva el resumen previo — la compresión es best-effort, nunca tira la sesión.

`ConversationHistory.to_messages_list()` compone el array final como `system + [resumen] + anclas + ventana reciente`. El resumen **no viaja como un mensaje `user` aparte**: como las anclas y la ventana siempre arrancan con un turno de usuario, eso dejaría dos mensajes `user` consecutivos — rompe la alternancia estricta que exige, por ejemplo, la API de mensajes de Anthropic (confirmado empíricamente: el propio pipeline de Instructor los fusiona). En cambio, el resumen se antepone al contenido del primer mensaje existente.

## Tier dinámico de audiencia

`app/tier_resolver.py` deriva, en cada turno, para quién está escrita la estimación — `executive`, `pm`, `developer` o `default` — a partir de una cadena de reglas regex puras sobre el transcript + `project_metadata` (NDA/regulatorio → `executive`, ≥2 keywords técnicas distintas → `developer`, equipo ≤2 → `pm`). La primera regla que matchea gana; el resolver devuelve el tier **y el nombre de la regla** que disparó, para que quede explicable (`GET /sessions/{id}` lo expone). Un override explícito (`tier=` en el form) siempre gana sobre la heurística. El tier resuelto alimenta el bloque `<audience>` del prompt, que ajusta tono y nivel de jerga sin tocar el schema de salida.

### `GET /api/v1/sessions/{session_id}`

Vista de debug de una sesión — no dispara ninguna llamada a LLM, solo lee el estado ya calculado:

```json
{
  "session_id": "...",
  "message_count": 4,
  "max_turns": 6,
  "metadata": { "...": "..." },
  "anchors_count": 1,
  "summary_chars": 312,
  "last_resolved_tier": "executive",
  "last_tier_rule": "nda_detected"
}
```

## Actor-Critic-Boss

`POST /sessions/{id}/estimate-acb` agrega una capa de auto-revisión sobre el turno conversacional:

- **Critic** (`app/critic.py`): un auditor independiente y stateless que recibe la estimación del actor (nunca la generó él) y la revisa contra 7 heurísticas (`math_error`, `hallucination`, `scope_mismatch`, `phase_imbalance`, `missing_assumption`, `unrealistic_estimate`, `tier_mismatch`), devolviendo un `CriticFeedback` **estructurado** (nunca prosa) con un veredicto (`accept` / `needs_iteration` / `reject`) y la lista de issues. Si el Critic mismo falla, se degrada a `accept` con confianza 0 — el pipeline nunca se cae por esto.
- **Boss** (`app/boss.py`): una máquina de estados pura (sin llamadas a LLM propias) que decide, según el veredicto del Critic, si aceptar, pedir una nueva iteración del actor (tejiendo el feedback en el prompt vía el bloque `<critic_feedback>`) o sintetizar un fallback. El fallback **nunca devuelve un sobre vacío**: anota las salvedades del Critic sobre el último borrador y reduce la confianza a la mitad (piso en 30, para no disparar la regla de "Out of scope:"). Tope de iteraciones: `BOSS_MAX_ITERATIONS` (3 por defecto — un borrador inicial + dos reintentos dirigidos).
- La sesión se actualiza **solo** con el resultado final — los borradores intermedios del actor son descartables, y el historial nunca carga el ruido del `<critic_feedback>` tejido en los prompts intermedios.
- Critic (y el summarizer de compresión) corren contra un grupo de Router dedicado (`estimator-auxiliary`, siempre OpenAI + `COMPRESSION_MODEL`) para no pagar el modelo primario en llamadas que no lo necesitan — se degrada solo al grupo primario si falta `OPENAI_API_KEY`.

> **Nota sobre el bug de aritmética documentado arriba**: con ACB, el actor puede hacer *más* llamadas estructuradas por turno (una por iteración) — así que la misma limitación de Instructor-agotando-reintentos tiene más superficie donde aparecer. No es un problema nuevo de ACB, es el mismo de siempre, con más exposición.

## Framework de evals

`evals/` corre el estimador contra un dataset dorado de 16 casos (`evals/golden_dataset.json`) y tres métricas determinísticas (`evals/metrics.py`) — viven en el repo, no delegan a un juez LLM, para que la suite diga *por qué* falló un caso sin gastar un LLM extra:

- **`SchemaAdherenceMetric`**: ¿la aritmética cuadra? ¿la regla de confianza baja se respeta? ¿la cantidad de fases cae en el rango esperado del caso?
- **`CostBoundsMetric`**: ¿el costo/duración total caen en el rango esperado? (los casos `expected_out_of_scope` esperan el sobre placeholder cost=0/duration=1).
- **`ContentRecallMetric`**: ¿el summary menciona los términos/tecnologías que el cliente pidió? Se salta en los casos out-of-scope.

```bash
uv run python -m evals.run --mode actor              # contra el actor simple
uv run python -m evals.run --mode acb --limit 5       # contra Actor-Critic-Boss, primeros 5 casos
uv run python -m evals.run --mode actor --output /tmp/report.json
uv run python -m evals.run --mode actor --http http://localhost:8000  # contra un server real en vez de in-process
```

El dataset cubre deliberadamente los bordes: casos out-of-scope (vago y adversarial/prompt-injection — un 400 del guardrail de input cuenta como el resultado esperado), los tres tiers no-default, y un caso de deadline ajustado. Una corrida contra la API real (`--mode actor`, sin filtrar) deja hoy **5/16 casos pasando las tres métricas** — el framework está cumpliendo su propósito: producir una baseline cuantitativa del CAG antes de comparar contra otras arquitecturas (ver "Stress-test del CAG" más abajo). La mayoría de los fallos son el mismo bug de aritmética de Instructor ya documentado (4-5 casos agotan los reintentos), y el resto son casos límite de calibración de costo/duración y de recall de contenido — señal real, no ruido del framework.

Cada ejecución se guarda en `evals/reports/` con sus métricas agregadas (tasa de acierto, error medio, abstención, latencia media y p95) y se compara con el informe anterior. Cómo lanzarla y cómo leer el panel de monitorización: [docs/evaluation.md](docs/evaluation.md). El diseño de cada pieza vive en los docstrings de `evals/dataset.py`, `evals/metrics.py`, `evals/report.py` y `evals/run.py`.

### Stress-test del CAG (`evals/stress/`)

Instrumenta el CAG y lo somete a tres escenarios de carga (multi-turno largo, adjuntos grandes, variación de tamaño) para tener un baseline cuantitativo antes de comparar contra otras arquitecturas (ej. RAG). Componentes:

- **`turn_observed`**: el evento unificado por turno que alimenta `evals/stress/results.csv`. No es solo un log: se construye como un objeto típado `TurnObservation` (Pydantic, `app/schemas.py`) que `EstimationService` loguea (`logger.info("turn_observed", **observation.model_dump())`) Y adjunta a la respuesta HTTP (`EstimationResponse.observation`, heredado por `ACBResponse`) — así el futuro runner de stress lo lee directo del JSON de la respuesta, sin tener que parsear logs con `capture_logs`.
- **`evals/stress/scenarios.py`**: tres perfiles de conversación sintética, cada uno con al menos 20 turnos guionados y un *fact-tracker* por turno (qué hecho debería sobrevivir en llamadas posteriores):
  - `growing` — el proyecto acumula requisitos sin parar; estresa si el nombre del proyecto (turno 1) sobrevive hasta el turno 20 como ancla o dentro del resumen.
  - `pivot` — el turno 5 cambia el stack (React Native → Flutter); prueba si `mentioned_technologies` acumula ambas tecnologías (comportamiento esperado) o pierde la primera (drift).
  - `contradiction` — el turno 3 fija un presupuesto, el turno 8 lo contradice; prueba cuál de los dos sobrevive en la metadata (debería ganar el más reciente).
- **`evals/stress/fixtures/build_pdfs.py`**: genera 4 PDFs sintéticos calibrados por tamaño de *texto extraído* (5/20/50/100 KB), no por peso de archivo — se relee cada uno con el mismo `pypdf` que usa `app.attachments.extract_text` en producción, para calibrar contra el extractor real y no contra lo que fpdf2 escribió. Determinístico y gitignoreado: se regenera con `uv run python -m evals.stress.fixtures.build_pdfs`. El de 100 KB es, a propósito, el que supera `MAX_ATTACHMENT_CHARS` (60.000) — sirve para medir el truncado en la curva de adjuntos grandes.
- **`evals/stress/metrics.py`**: tres métricas nuevas, en un módulo separado de `evals/metrics.py` porque operan sobre otro shape (`TurnObservation`/snapshot de sesión, no `(GoldenCase, EstimationResult)`) aunque reusan el mismo `MetricResult`:
  - `LatencyBudgetMetric(budget_ms)` / `CostBudgetMetric(budget_usd)` — evalúan un `TurnObservation` contra un presupuesto fijo.
  - `MemoryDriftMetric(fact, fact_field)` — evalúa el snapshot de `GET /sessions/{id}` buscando si un hecho sigue siendo recuperable (substring case-insensitive) en `metadata.project_name`/`mentioned_technologies`/`agreed_scope`, en `summary` (texto del resumen acumulado — campo agregado a `SessionInfoResponse` en este bloque, antes solo exponía `summary_chars`), en `anchors` (texto de los mensajes promovidos a ancla, no solo `anchors_count` — mismo motivo, agregado también acá), o en el snapshot completo (`fact_field="any"`).
- **`evals/stress/run.py`**: el runner que corre los 3 escenarios × 5 tamaños de adjunto × N repeticiones contra sesiones reales (in-process por defecto vía `httpx.AsyncClient` + `ASGITransport`, con `--concurrency` para no tardar horas; `--http BASE` para apuntar a un server real) y vuelca una fila de CSV por turno a `evals/stress/results.csv`. El adjunto se sube solo en el primer turno de cada conversación (el texto extraído queda tejido en el historial persistido desde ese turno, así que repetirlo en los 20 solo multiplicaría el costo). No hace falta truncar a N ∈ {1,3,6,10,20} en corridas separadas: cada conversación corre sus 20 turnos una sola vez y el propio `turn_index` de cada fila es la N de la curva de recall.
- **`evals/stress/report.py`**: genera `evals/stress/REPORT.md` a partir del CSV -- tabla resumen por escenario × tamaño de adjunto, tres curvas (latencia vs tokens, costo por turno acumulado vs turn_index, recall vs N) y dos párrafos de lectura calculados desde los datos reales (ningún número hardcodeado).
- **`evals/stress/REPORT.md`**: el reporte de la corrida real completa (45 conversaciones intentadas, hasta 900 llamadas). Hallazgos: el recall del fact-tracker cae por debajo de 0.8 ya en el turno 2; solo 5/45 conversaciones (11%) llegan completas al turno 20, y los cortes se concentran en turnos específicos (6 de las conversaciones rotas del escenario `contradiction` fallan exactamente en el turno 8, el que le pide al modelo recalcular costos tras la corrección de presupuesto) más que distribuirse parejo -- la vía actor-sin-Critic/Boss que ejercita el runner es frágil ante ese tipo de turno en particular.

## Embedding pipeline

Búsqueda semántica sobre presupuestos históricos (`data/budgets_sample.json`, 15 presupuestos reales de fintech/e-commerce/healthcare/industrial): cada presupuesto se parte en chunks, se vectoriza, y se persiste en Postgres con pgvector -- un documento + sus chunks por transacción, consultables después por similitud coseno vía `POST /search`.

- **`app/embedding_pipeline/chunker.py`**: `JSONStructuralChunker` -- un componente de un presupuesto = un chunk, sin overlap ni splitting. El texto de cada chunk prepende el contexto del presupuesto padre (proyecto, sector, año, tecnología principal) al detalle del componente, para que un chunk aislado no pierda a qué cliente pertenece.
- **`app/embedding_pipeline/embedder.py`**: `OpenAIEmbedder` sobre `text-embedding-3-small` (1536 dims). Cliente **síncrono** a propósito (no el `AsyncOpenAI` que ya usa `app.services.openai_client` para moderación) -- batching de hasta 100 chunks por llamada, reintento exponencial simple ante `RateLimitError` (1s/2s/4s), y `PRICE_PER_1M_INPUT_TOKENS_USD` como constante de módulo para estimar costo.
- **`app/db.py`**: engine + `async_sessionmaker` de SQLAlchemy sobre `DATABASE_URL`, y la dependency `get_session` que FastAPI inyecta por request.
- **`app/embedding_pipeline/models.py`**: `Document`/`Chunk`, el reflejo ORM de las tablas creadas por la migración (ver "Persistencia en pgvector" más abajo).
- **`app/embedding_pipeline/router.py`**: `POST /embeddings/ingest` y `POST /search`. Ambos handlers son `async def` (necesitan `await` contra la sesión de base), pero las llamadas al embedder (`embed_many`/`embed_one`) siguen siendo síncronas y bloqueantes -- se delegan a un hilo con `asyncio.to_thread` para no congelar el event loop mientras esperan a la API de OpenAI. `OpenAIEmbedder()` se instancia dentro de cada handler, no como singleton de módulo, para no romper el arranque de toda la app si algún día corre sin `OPENAI_API_KEY`.
- **`app/embedding_pipeline/SANITY_CHECK.md`**: validación con las tres parejas de referencia. Hallazgo real que vale la pena leer: la pareja de textos cercanos dio 0.5957, por debajo del umbral orientativo de 0.6 -- queda documentado tal cual, sin forzar el resultado (ver la discusión completa en el archivo).

### Cómo invocar los endpoints

Ingestar un documento (un presupuesto = un documento; `content` tiene la misma forma que una entrada de `data/budgets_sample.json`):

```bash
curl -X POST http://localhost:8000/embeddings/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "source_path": "data/budgets_sample.json#BUD-2024-001",
    "document_type": "historical_budget",
    "content": <un elemento de budgets_sample.json>
  }'
```

Un `source_path` ya ingestado devuelve `409` con el `document_id` existente, en vez de duplicar el documento.

Buscar por similitud sobre lo ya ingestado:

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "OAuth 2.0 authentication backend for fintech", "k": 5}'
```

Los dos también se pueden probar desde `/docs` (Swagger UI).

### Cómo correr los scripts

**`scripts/seed_corpus.py`**: ingesta el corpus completo (`data/budgets_sample.json`, un `POST /embeddings/ingest` por presupuesto). Idempotente -- correrlo de nuevo reporta los documentos ya existentes en vez de duplicarlos.

**`scripts/query_examples.py`**: ejercita `POST /search` con cinco queries elegidas para mirar el corpus desde ángulos distintos (match directo, reformulación semántica, dominio ajeno, consulta ambigua, consulta muy específica) e imprime el top-5 de cada una. Reemplaza a `compare.py` de la etapa anterior del pipeline (que medía similitud entre dos textos sueltos, sin tocar la base). La salida de una corrida real contra el corpus completo queda en `output_examples.txt`.

Los dos scripts hablan por HTTP con el servicio, así que primero tiene que estar corriendo y con las migraciones aplicadas (ver "Persistencia en pgvector"). En Docker las aplica el entrypoint al arrancar:

**Dentro del contenedor:**

```bash
docker compose up -d --wait
docker compose exec ai-service python scripts/seed_corpus.py
docker compose exec ai-service python scripts/query_examples.py
```

**Fuera del contenedor** (con `.env` cargado y `DATABASE_URL` apuntando al Postgres mapeado al host):

```bash
uv run alembic upgrade head
uv run python scripts/seed_corpus.py --base-url http://localhost:8000
uv run python scripts/query_examples.py --base-url http://localhost:8000
```

## Persistencia en pgvector

El pipeline de embeddings persiste cada presupuesto ingestado en Postgres (`pgvector/pgvector:pg16`, servicio `vector-db` en `docker-compose.yml`), con un esquema relacional gestionado por Alembic (`alembic/versions/0001_initial_schema.py`).

**Dos tablas (`documents` + `chunks`), no una.** Un presupuesto produce N chunks; una sola tabla repetiría la metadata del documento padre en cada fila de chunk, perdiendo integridad referencial. Con `chunks.document_id → documents.id` y `ON DELETE CASCADE`, borrar un documento borra automáticamente todos sus chunks -- lo garantiza la base, no el código de aplicación.

**`metadata` como JSONB en ambas tablas, no columnas tipadas para todo.** Lo estable de cada fila (tipo de documento, tipo de chunk, fechas) vive en columnas propias, tipadas y validables de forma nativa. Lo que varía según el contenido o que el chunker puede ir enriqueciendo (sector del cliente, tecnologías mencionadas, complejidad) va en JSONB -- agregar un atributo nuevo ahí no exige una migración de esquema. El índice GIN sobre `metadata` mantiene esas consultas indexadas pese a la flexibilidad.

**`cosine_distance` (operador `<=>`), no `l2_distance` ni `max_inner_product`.** Los embeddings de `text-embedding-3-small` están normalizados, así que con vectores normalizados coseno y producto interno dan el mismo ranking -- la elección es por consistencia con la convención más establecida en RAG, y porque cuando se agregue un índice HNSW, su operator class (`vector_cosine_ops`) tiene que coincidir con el operador que usa la query. Un mismatch entre operador e índice hace que Postgres ignore el índice y caiga a sequential scan sin avisar; alinear esto desde el inicio evita ese problema.

**Sin índice vectorial todavía, a propósito.** Con el volumen actual (15 documentos, unas decenas de chunks), un sequential scan completo responde en cientos de milisegundos -- aceptable, y además es la referencia contra la que se mide el impacto real de cualquier índice (HNSW, IVFFlat) antes de adoptarlo. Optimizar antes de tener ese baseline sería medir a ciegas.

Dos decisiones menores, de la misma migración: `embedding` es nullable (separa "persistir el chunk" de "calcular su vector" -- hoy se insertan juntos en la misma transacción, pero el esquema no cierra la puerta a una ingesta diferida más adelante), y `vector(1536)` tiene la dimensión fija al modelo de embeddings en uso -- cambiar de modelo implica reembeber todo el corpus, no es un parámetro que se ajuste en caliente.

## Estimación con fuentes verificables

`POST /estimate/grounded` estima un proyecto nuevo a partir de presupuestos históricos y hace que **cada línea** (cada componente) cite el fragmento concreto del que se derivó. Un verificador comprueba por código que cada fragmento citado exista realmente entre los que se le entregaron al modelo.

```bash
curl -X POST localhost:8000/estimate/grounded -H "Content-Type: application/json" \
  -d '{"query": "Real-time payment gateway with fraud detection", "k": 5}'
```

Cuerpo de la petición: `query` (obligatorio), `k` (default 5), `search_mode` (`hybrid` por defecto, o `vector`) y `rerank` (default `false`).

La respuesta trae `estimate` (resumen y líneas con `hours`, `rationale`, `grounded` y `sources` con `chunk_id`, `document_id` y `evidence` textual), `citation_report` (por línea: fundamentada, cita colgante o sin datos suficientes), `claimed_hours` frente a `verified_hours`, `retrieved_chunks` (el contexto exacto que recibió el modelo) y un `request_id` que correlaciona todos los logs de la petición.

Reglas que se cumplen siempre: una línea fundamentada tiene al menos una fuente; una línea sin soporte tiene 0 horas y su `rationale` empieza con `Insufficient data:`; el total nunca lo calcula el modelo. Si una cita apunta a un fragmento que no estaba en el contexto, el servicio le pide una corrección (un reintento) y deja el hallazgo visible en el informe y en los logs.

El diseño, el informe de verificación y la línea base de calidad (RAGAS) están en `calidad-generacion-ragas.md`.

## Agente de estimación

`POST /estimate/agent` recibe la transcripción de una reunión y devuelve la estimación junto con la traza de cada decisión. Un bucle escrito a mano sobre la Responses API de OpenAI deja que el modelo decida cuántas búsquedas hacer y en qué orden: separa el proyecto en componentes, busca presupuestos históricos para cada uno (`search_budgets`, que reutiliza la búsqueda híbrida con reranking), calcula con `calculate_estimate` (mediana de las referencias más un 15 % de contingencia) y comprueba el resultado con `validate_estimate`. Ninguna de las dos funciones de cálculo llama a un modelo.

```bash
python3 -c "import json,sys; print(json.dumps({'transcript': open(sys.argv[1]).read(), 'model': 'gpt-5-mini', 'effort': 'low'}))" \
  evals/agent/transcripts/simple.txt \
  | curl -X POST localhost:8000/estimate/agent -H "Content-Type: application/json" -d @-
```

Cuerpo de la petición: `transcript` (obligatorio, entre 50 y 60 000 caracteres), `model` (por defecto `gpt-5`) y `effort` (`minimal`, `low`, `medium` o `high`; por defecto `medium`). La respuesta trae `result` (la estimación por componente, `total_hours`, la traza estructurada, iteraciones, búsquedas y tokens) y `rendered_trace` con la traza en texto.

Para ver la traza por consola sin pasar por HTTP:

```bash
PYTHONPATH=. uv run python scripts/run_agent.py evals/agent/transcripts/complex.txt --out evals/agent/trace_complex.txt
```

El diseño, la traza de la transcripción compleja y las limitaciones observadas están en `agente-estimacion.md`.

## Grafo de estimación

`POST /estimate/graph` ejecuta el mismo flujo de estimación como un grafo de LangGraph: `extract_requirements → classify_components → search_budgets → generate_estimate → validate_and_consolidate`, y una arista condicional que cierra con `status = "validated"` o `"needs_review"`. El estado es un `TypedDict` con acumuladores, cada ejecución se guarda en el PostgreSQL del proyecto (checkpointer con `thread_id` igual al `estimation_id`) y cada nodo abre un span de Logfire. El LLM solo elige qué referencias son comparables; las horas las calcula el código.

```bash
python3 -c "import json,sys; print(json.dumps({'transcript': open(sys.argv[1]).read()}))" \
  evals/agent/transcripts/logistics_platform.txt \
  | curl -X POST localhost:8000/estimate/graph -H "Content-Type: application/json" -d @-

curl localhost:8000/estimate/graph/<estimation_id>   # estado persistido de una ejecución
```

La pestaña "🕸️ Grafo de estimación" de Streamlit ejecuta el grafo y consulta el estado guardado. Para ver la traza de una ejecución (árbol de spans con duraciones, sin cuenta ni token de Logfire):

```bash
PYTHONPATH=. uv run python scripts/run_graph.py evals/agent/transcripts/complex.txt --out evals/graph/trace_complex.txt
```

El diseño, los resultados, los tiempos por nodo y las limitaciones están en `grafo-estimacion.md`.

## Estimación multiagente

`POST /estimate/agents` reorganiza la estimación como un supervisor que coordina cuatro agentes especializados (`requirements_extractor`, `budget_searcher`, `estimate_generator`, `coherence_validator`), cada uno con acceso solo a sus herramientas; el extractor no tiene ninguna. El supervisor está hecho a mano con `StateGraph` y `Command`: cada decisión de enrutado queda en la traza y en el estado. Si la estimación no es fiable (confianza baja, componentes sin ninguna referencia histórica o fuera de rango) la ejecución se pausa con `interrupt()` sobre el checkpointer de Postgres y responde `status = "awaiting_human_review"`; `POST /estimate/agents/{id}/resume` la reanuda con la decisión de una persona (`approve`, `adjust` o `reject`). Cada acción de cada agente se audita con `structlog`.

```bash
python3 -c "import json,sys; print(json.dumps({'transcript': open(sys.argv[1]).read()}))" \
  evals/multiagent/transcripts/orbita_edge_case.txt \
  | curl -X POST localhost:8000/estimate/agents -H "Content-Type: application/json" -d @-

curl -X POST localhost:8000/estimate/agents/<estimation_id>/resume -H "Content-Type: application/json" \
  -d '{"decision": "approve", "note": "revisado"}'
```

Para ver una ejecución completa con pausa y reanudación, con su traza local:

```bash
PYTHONPATH=. uv run python scripts/run_multiagent.py evals/multiagent/transcripts/orbita_edge_case.txt \
  --decision adjust --hours "QKD=320" --out evals/multiagent/trace_orbita_edge_case.txt
```

El diseño, los umbrales de la pausa, los resultados y las limitaciones están en `multiagente.md`.

## Estructura

```
master-ai-engineering/
├── streamlit_app.py             # Cliente web (6 pestañas: formulario, conversación, estimación con fuentes, agente, grafo y agentes con revisión humana; todas bloqueantes)
├── Dockerfile                    # Imagen del proyecto, en dos etapas y sin root (servicio IA y cliente comparten imagen)
├── docker-entrypoint.sh          # Aplica las migraciones y ejecuta el comando (exec)
├── docker-compose.yml           # Cliente (único puerto público) + servicio IA + Postgres/pgvector + Redis Stack
├── docker-compose.dev.yml       # Override de desarrollo: puertos de depuración, código montado, recarga
├── .env.example                  # Plantilla de variables, sin valores reales
├── docs/deployment-local.md      # Arranque con Docker y las 5 comprobaciones
├── alembic.ini
├── alembic/
│   ├── env.py                    # Lee DATABASE_URL del entorno, registra el tipo `vector` para autogenerate
│   └── versions/
│       └── 0001_initial_schema.py  # Extensión vector + tablas documents/chunks + índices no-vectoriales
├── data/
│   └── budgets_sample.json      # 15 presupuestos históricos reales (fintech/e-commerce/healthcare/industrial)
├── scripts/
│   ├── seed_corpus.py             # Ingesta data/budgets_sample.json completo, un POST /embeddings/ingest por presupuesto (idempotente)
│   ├── query_examples.py          # Ejercita POST /search con 5 queries representativas del corpus
│   ├── run_agent.py               # Ejecuta el agente de estimación sobre una transcripción e imprime su traza
│   ├── run_graph.py               # Ejecuta el grafo de estimación y escribe su traza local (árbol de spans)
│   ├── verify_compose.sh          # Las 5 comprobaciones del despliegue con Docker (puertos, token, estimación, persistencia)
│   └── run_multiagent.py          # Ejecuta el flujo multiagente hasta la pausa, lo reanuda desde el checkpoint y escribe la traza
├── evals/
│   ├── dataset.py                # GoldenCase + load_dataset()
│   ├── golden_dataset.json       # 16 casos dorados
│   ├── metrics.py                # SchemaAdherenceMetric, CostBoundsMetric, ContentRecallMetric
│   ├── run.py                     # CLI: uv run python -m evals.run --mode actor|acb
│   ├── agent/                     # Transcripciones de prueba del agente y la traza de la compleja
│   ├── graph/                     # Trazas locales del grafo de estimación (una por transcripción)
│   ├── multiagent/                # Transcripción de caso límite y traza de la ejecución con pausa humana
│   └── stress/
│       ├── scenarios.py           # 3 perfiles multi-turno (growing/pivot/contradiction) para el stress-test del CAG
│       └── fixtures/
│           └── build_pdfs.py      # Genera 4 PDFs calibrados (5/20/50/100 KB de texto extraído) -- gitignoreados, se regeneran
├── tests/
│   ├── conftest.py
│   ├── test_api.py              # Endpoints, códigos de error, prompt_version
│   ├── test_attachments.py      # Truncado al tope MAX_ATTACHMENT_CHARS
│   ├── test_cache.py            # Clave de cache exact-match
│   ├── test_semantic_cache.py   # Bucket, hit/miss por similitud, log_only (Redis Stack real + vectorizer fake)
│   ├── test_config.py           # Settings
│   ├── test_llm_service.py      # latency_ms/cost_usd del wrapper (frescos y en cache hit)
│   ├── test_schemas.py          # Validación Pydantic de los schemas (incluido EstimationResult, CriticFeedback)
│   ├── test_sessions.py         # ConversationHistory, ProjectMetadata (unitarios)
│   ├── test_sessions_integration.py  # Sesiones end-to-end (httpx.AsyncClient), incluido ACB y turn_observed
│   ├── test_tier_resolver.py    # Cadena de reglas del tier dinámico
│   ├── test_compression.py      # Detección de anclas, política de compresión
│   ├── test_boss.py             # Máquina de estados Actor-Critic-Boss
│   ├── test_evals.py            # Dataset dorado + métricas del framework de evals
│   ├── test_stress_scenarios.py # Los 3 perfiles de evals/stress/scenarios.py
│   ├── test_build_pdfs.py       # Generación de PDFs calibrados
│   ├── test_stress_metrics.py   # LatencyBudgetMetric, CostBudgetMetric, MemoryDriftMetric
│   ├── test_stress_run.py       # Funciones puras del runner (adjuntos, percentil, filas de CSV)
│   ├── test_stress_report.py    # Generador de REPORT.md (completion stats, failure hotspot)
│   ├── test_embedding_schemas.py  # Validación Pydantic del embedding_pipeline
│   ├── test_embedding_chunker.py  # JSONStructuralChunker: 1 chunk por componente, contexto del padre
│   ├── test_embedding_embedder.py # OpenAIEmbedder con cliente mockeado: batching, orden, reintentos
│   ├── test_embedding_router.py   # POST /embeddings/ingest + POST /search: 200/409/422/500 (embedder y sesión de base mockeados)
│   ├── test_stream_and_ui.py    # Streamlit vía AppTest (mock de httpx), incluido el envío del token
│   ├── test_service_token.py    # Token de servicio: middleware, rutas exentas, ninguna ruta sin proteger, cabecera del cliente
│   ├── test_request_metrics.py  # Métricas por petición: tokens, coste, estado, sin contenido; resumen y p95
│   ├── test_eval_report.py      # Agregación del informe de evaluación y detección de regresiones
│   └── prompts/
│       ├── test_estimation_v1.py
│       ├── test_estimation_v2.py
│       └── test_session_prompt.py
├── app/
│   ├── main.py                  # App FastAPI + logging + endpoint /health
│   ├── config.py                # Configuración desde .env
│   ├── service_token.py         # Middleware del token de servicio (X-Service-Token) y cabecera de los clientes
│   ├── observability.py         # Middleware de métricas por petición (latencia, tokens, coste, estado)
│   ├── metrics_store.py         # Registro JSON Lines de esas métricas y su resumen (media, p95, tasa de error)
│   ├── schemas.py                # EstimationRequest/Response, EstimationResult, Phase, CriticFeedback, BossTrace, enums
│   ├── sessions.py                # ProjectMetadata, ConversationHistory (anclas+resumen), SessionStore
│   ├── tier_resolver.py           # Tier dinámico de audiencia (cadena de reglas)
│   ├── critic.py                  # Critic: auditoría independiente de una EstimationResult
│   ├── boss.py                    # Boss: máquina de estados accept/iterate/synthesize
│   ├── attachments.py             # Extracción local de texto (pypdf / python-docx)
│   ├── logging_config.py         # structlog (consola en dev, JSON en prod)
│   ├── compression/
│   │   ├── anchors.py             # AnchorDetector (heuristic + llm)
│   │   ├── summarizer.py          # CumulativeSummarizer
│   │   └── policy.py              # CompressionPolicy / apply_compression
│   ├── guardrails/
│   │   ├── input.py               # check_input: moderación + prompt-injection + PII
│   │   └── output.py              # enforce_scope_response: filtro de confianza baja
│   ├── prompts/
│   │   ├── loader.py              # render_estimation_prompt, render_session_prompt, render_critic_prompt...
│   │   ├── estimation/{v1,v2}/    # Templates Jinja2 de estimación (incluido <audience>)
│   │   ├── metadata_extraction/v1/  # Templates Jinja2 de extracción de metadata
│   │   ├── conversation_summary/v1/ # Templates del summarizer acumulativo
│   │   └── critic/v1/             # Templates del Critic
│   ├── routers/
│   │   ├── estimations.py         # POST /estimate (guardrails + cache semántica + Instructor) -- router delgado + lógica juntos, ver nota abajo
│   │   └── sessions.py            # POST /sessions, GET /sessions/{id} -- delgado, delega /estimate y /estimate-acb a EstimationService
│   ├── services/
│   │   ├── estimation.py          # EstimationService: orquesta el turno conversacional (actor + ACB), separado de FastAPI/HTTPException
│   │   ├── llm_service.py         # Wrapper LiteLLM: fallback, cache exact-match, Instructor, multi-turno, grupo auxiliar. Cada llamada devuelve model/provider/tokens/latency_ms/cost_usd (0.0 en cache hit)
│   │   ├── openai_client.py       # Cliente OpenAI compartido ASYNC (moderación) -- no lo usa embedding_pipeline, ver nota abajo
│   │   ├── semantic_cache.py      # Cache semántica: redisvl + Redis Stack
│   │   ├── metadata_extraction.py # Segunda llamada al LLM que extrae project_metadata
│   │   └── cache.py                # Cache exact-match sobre Redis
│   ├── db.py                      # Engine + async_sessionmaker de SQLAlchemy sobre DATABASE_URL, dependency get_session
│   ├── graph/                     # Grafo de estimación (LangGraph): state, nodes, build, runtime (checkpointer Postgres), observability (Logfire), diagram, router
│   ├── multiagent/                # Supervisor y agentes especializados: state, supervisor, agents, privilege (privilegios y auditoría), gate (revisión humana), build, runtime, router, diagram
│   └── embedding_pipeline/        # Chunking, embeddings y búsqueda semántica sobre presupuestos históricos
│       ├── schemas.py             # Budget, BudgetComponent, Chunk, EmbeddedChunk, IngestRequest/Response, SearchRequest/Response
│       ├── chunker.py             # JSONStructuralChunker: 1 componente = 1 chunk
│       ├── embedder.py            # OpenAIEmbedder (cliente SÍNCRONO propio, batching, reintentos)
│       ├── models.py              # Document/Chunk: ORM de las tablas persistidas en pgvector
│       ├── router.py              # POST /embeddings/ingest, POST /search
│       └── SANITY_CHECK.md        # Validación con las 3 parejas de referencia (coseno, sin numpy)
```

> **Nota de arquitectura:** `EstimationService` cubre *solo* el camino conversacional (`/estimate`, `/estimate-acb`) -- es un refactor deliberadamente incremental, no una migración completa. El formulario de un solo turno (`estimations.py`) se queda con la orquestación inline por ahora; se migra a un service propio cuando una necesidad concreta lo justifique, no antes, para no arriesgar código ya estable sin necesidad real.

## Tests

```bash
uv run pytest -v
```

Todos corren con mocks de LLM (sin API keys reales para generar estimaciones) y la cache semántica deshabilitada por default vía fixture (ver `tests/conftest.py` — su vectorizer hace una llamada real de embeddings al construirse, que no tiene sentido pagar en toda la suite). Redis sí debe estar corriendo (Stack, no vanilla) porque el wrapper lo usa en cada llamada:

- Endpoints y mapeo de errores HTTP (`400`, `422`, `500`, `502`, `503`), incluida la versión de prompt.
- Validación pura de Pydantic (`EstimationRequest`, `EstimationResult`, `ReferenceProject`): límites de longitud, enum inválido, campo requerido faltante, las reglas de negocio de `EstimationResult` (suma de fases, prefijo "Out of scope:").
- Clave de cache exact-match (determinismo, sensibilidad a cada parámetro).
- **Cache semántica** (`test_semantic_cache.py`, contra Redis Stack real con un vectorizer fake controlado a mano): bucket determinístico y sensible a cada campo; hit con texto parecido en el mismo bucket; miss con texto no relacionado; miss cruzando buckets aunque el texto sea idéntico; `log_only` nunca sirve un hit.
- Templates de prompt (`v1` y `v2`): contenido literal de la descripción, bloques condicionales mutuamente excluyentes, `reference_projects`, versión inexistente, semántica de `StrictUndefined`, prompt de sesión (metadata vacía/poblada, instrucción de ajustar alcance solo en el flujo conversacional).
- Streamlit (`AppTest`) con `httpx.MockTransport`: formulario, respuesta estructurada, validación, turno conversacional.
- **Integración de sesiones** (`test_sessions_integration.py`, con `httpx.AsyncClient` sobre la app vía `ASGITransport`): `project_metadata` se actualiza y se fusiona a través de dos turnos; el contenido de un PDF adjunto efectivamente llega al LLM; la ventana deslizante nunca manda más de `MAX_CONVERSATION_TURNS` turnos al modelo (contando el resumen fusionado) aunque la sesión tenga más historial acumulado; `GET /sessions/{id}` refleja la compresión y el tier; `/estimate-acb` acepta en la primera pasada y, por separado, itera con el feedback del Critic realmente tejido en el segundo prompt del actor; el evento `turn_observed` (vía `structlog.testing.capture_logs`) trae los 13 campos y `turn_index` es un contador único de la sesión, compartido entre `/estimate` y `/estimate-acb`.
- **Tier dinámico** (`test_tier_resolver.py`): cada regla de la cadena (NDA, regulatorio, keywords técnicas, equipo chico), precedencia entre reglas, override explícito.
- **Compresión** (`test_compression.py`): el detector heurístico de anclas matchea/no matchea; la política no hace nada bajo el tope, evicta a resumen o promueve a ancla según corresponda, es idempotente.
- **`ConversationHistory`** (`test_sessions.py`): `to_messages_list` nunca deja dos mensajes del mismo rol consecutivos (el resumen se fusiona, no se agrega aparte).
- **Boss** (`test_boss.py`): acepta en la primera pasada, itera y después acepta, sintetiza en `reject` y al agotar el presupuesto de iteraciones, el piso de confianza sintetizada nunca cruza el umbral de "Out of scope:".
- **Grafo de estimación** (`tests/graph/`, sin red): orden de los nodos, cálculo desde las referencias elegidas, las dos salidas de la arista condicional, acumuladores, búsqueda fallida, aislamiento de hilos del checkpointer, endpoint y un span por nodo.
- **Estimación multiagente** (`tests/multiagent/`, sin red): enrutado del supervisor y sus frenos, privilegios y auditoría, condiciones de la pausa humana, reanudación desde el checkpoint sin filas duplicadas, endpoints (`409`, `404`, `502`) y la pestaña de Streamlit.
- **Framework de evals** (`test_evals.py`): el dataset dorado carga completo (16 casos, ids únicos) y cada métrica (`SchemaAdherenceMetric`, `CostBoundsMetric`, `ContentRecallMetric`) se prueba por separado con resultados sintéticos.

## Cómo mejorar las estimaciones

El "conocimiento" del sistema son los ejemplos few-shot de `app/prompts/estimation/v1/examples.j2` (y `v2/examples.j2`). Para mejorar la calidad, agregá ejemplos ahí con el mismo formato que los existentes (summary, `confidence_pct` único por ejemplo, fases con sus propios `duration_weeks`/`cost_eur`/`summary`, totales) — no hace falta tocar código Python. Cada ejemplo nuevo aumenta los tokens de entrada de cada petición, y por tanto su coste.
