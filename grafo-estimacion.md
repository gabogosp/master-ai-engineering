# Grafo de estimación (LangGraph)

El flujo de estimación se expresa como un grafo de estados de LangGraph dentro del servicio IA. Recibe la transcripción de una reunión y devuelve la estimación estructurada con su `status`. Hacia el exterior no cambia nada: el backend de negocio solo ve un endpoint más (`POST /estimate/graph`) con una respuesta del mismo tipo que los anteriores.

El grafo es secuencial. La ejecución en paralelo de las búsquedas, los reintentos, el fallback y la intervención humana quedan fuera de este alcance.

## 1. El grafo

```
START → extract_requirements → classify_components → search_budgets
      → generate_estimate → validate_and_consolidate ─┬─ válido ───→ mark_validated ──────┐
                                                      └─ con issues → mark_needs_review ──┴→ END
```

| Nodo | Qué hace | Quién decide |
|---|---|---|
| `extract_requirements` | De la transcripción a una lista de requisitos, en inglés, uno por capacidad. | LLM (salida estructurada) |
| `classify_components` | Agrupa los requisitos en componentes presupuestables, con categoría y una consulta de búsqueda en inglés. | LLM (salida estructurada) |
| `search_budgets` | Para cada componente recupera presupuestos de referencia, uno tras otro. Reutiliza `search_budgets` del agente, que envuelve la búsqueda híbrida con reranking. | Código |
| `generate_estimate` | El LLM elige qué referencias son comparables; el código calcula las horas (mediana de las elegidas más un 15 % de contingencia). | LLM elige, código calcula |
| `validate_and_consolidate` | Recalcula el total desde los componentes y aplica las comprobaciones deterministas de `validate_estimate`. | Código |
| `mark_validated` / `mark_needs_review` | Fijan el `status` final según el resultado de la validación. | Código (arista condicional) |

Ninguna cifra de horas sale de un modelo: el modelo solo juzga qué referencias se parecen. Es la misma regla del agente de estimación, que aquí se conserva.

## 2. Estado compartido

`EstimationState` (`app/graph/state.py`) es un `TypedDict`. Cada nodo recibe el estado completo y devuelve una actualización parcial.

| Campo | Tipo | Reducer |
|---|---|---|
| `transcript` | `str` | reemplazo |
| `requirements` | `list[str]` | reemplazo |
| `components` | `list[Component]` | reemplazo |
| `budget_matches` | `list[BudgetMatch]` | **acumulador** (`operator.add`): crece componente a componente |
| `estimate` | `dict` | reemplazo |
| `validation` | `dict` | reemplazo |
| `status` | `"validated"` \| `"needs_review"` | reemplazo |
| `errors` | `list[str]` | **acumulador**: problemas no fatales (una búsqueda que falló, una posición inválida) |

Los nodos reciben sus dependencias (cliente de OpenAI, fábrica de sesiones de base de datos, embedder) por inyección, no por importación. Por eso los tests recorren el grafo completo sin red ni base de datos.

## 3. Arista condicional

Al salir de `validate_and_consolidate`, una función de enrutado (`route_after_validation`) lee `validation["valid"]`: si es verdadero va a `mark_validated`; si no, a `mark_needs_review`. Cualquier issue lleva a revisión. En la práctica, un componente sin referencia (costeado en 0 h) basta para dejar la estimación en `needs_review`, que es lo que se quiere: una cifra de 0 h no debe pasar por válida.

## 4. Persistencia

`AsyncPostgresSaver` guarda un checkpoint tras cada nodo en el mismo PostgreSQL del proyecto (el de pgvector). Crea sus propias tablas (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) con `setup()` la primera vez y convive con las de embeddings.

- **`thread_id`:** el identificador de la estimación (un UUID generado por ejecución). Dos ejecuciones nunca comparten hilo; reutilizar uno acumularía las listas de los acumuladores.
- **Lectura:** `GET /estimate/graph/{estimation_id}` devuelve el estado persistido de una ejecución anterior.
- **Conexión:** el checkpointer usa psycopg, no asyncpg. Se deriva el DSN de `DATABASE_URL` quitando el sufijo `+asyncpg`, y se abre un pool (`autocommit`, `prepare_threshold=0`, `dict_row`), que es lo que `AsyncPostgresSaver` requiere.
- **Arranque perezoso:** el grafo se construye en la primera petición, no al iniciar el servicio. Si las tablas del checkpointer no estuvieran accesibles, el resto de los endpoints sigue funcionando. El pool se cierra en el `lifespan` de la aplicación.

Cada ejecución completa deja 8 checkpoints (entrada, un paso por nodo y el final).

## 5. Observabilidad (Logfire)

Se usa Logfire. Cada nodo envuelve su cuerpo en un `logfire.span("node: ...")` con atributos propios del paso (número de requisitos, de componentes, de referencias, horas totales, issues). `search_budgets` abre además un span hijo por componente. Una ejecución completa cuelga de un span `estimation run <id>`.

La instrumentación automática añade las llamadas a la Responses API de OpenAI y a embeddings (`instrument_httpx`), las consultas de recuperación (`instrument_asyncpg`), los guardados del checkpoint (`instrument_psycopg`) y las peticiones HTTP (`instrument_fastapi`).

**Traza local, sin cuenta ni token.** Logfire solo envía spans a su nube si existe `LOGFIRE_TOKEN` (`send_to_logfire="if-token-present"`). Sin token el proceso queda local. Para poder revisar una ejecución sin depender de la nube, `app/graph/observability.py` incluye `SpanTreeRecorder`, un exportador en proceso que conserva los spans terminados y los muestra como árbol con el instante de inicio y la duración. `scripts/run_graph.py` lo usa y escribe el resultado en un archivo. Los atributos que añade la instrumentación sin aportar información (rutas de código, hilos, datos de conexión) se ocultan, y las sentencias SQL no llevan parámetros, de modo que los vectores de embedding no aparecen.

Para enviar las mismas trazas a la nube de Logfire basta con definir `LOGFIRE_TOKEN`; el código no cambia.

## 6. Cómo ejecutarlo

```bash
# Servicio completo
docker compose up -d --build servicio_ia
python3 -c "import json,sys; print(json.dumps({'transcript': open(sys.argv[1]).read()}))" \
  evals/agent/transcripts/logistics_platform.txt \
  | curl -X POST localhost:8000/estimate/graph -H "Content-Type: application/json" -d @-

# Una ejecución con traza en archivo
PYTHONPATH=. uv run python scripts/run_graph.py evals/agent/transcripts/complex.txt --out evals/graph/trace_complex.txt
```

La respuesta trae `estimation_id`, `status`, `estimate` (componentes con horas, referencias y justificación, total y supuestos), `validation`, `requirements`, `components` y `errors`.

## 7. Resultados

Modelo `gpt-5-mini` con esfuerzo `low` para los tres pasos con LLM. Dos transcripciones: `complex.txt` (sistema de reparto con SAP, app móvil y panel) y `logistics_platform.txt` (plataforma logística con los mismos cuatro bloques). Las trazas completas están en `evals/graph/`.

| Transcripción | Componentes | Total (h) | Sin referencia | Status |
|---|---|---|---|---|
| `complex.txt` | 4 | 442,7 / 494,5 | app móvil | `needs_review` |
| `logistics_platform.txt` | 4 | 442,7 / 460,0 | app móvil | `needs_review` |

La app móvil queda sin referencia porque el corpus (15 presupuestos) no contiene ninguna aplicación de reparto con modo offline, y el selector lo reconoce en lugar de forzar una analogía.

**Dónde se va el tiempo** (traza de `complex.txt`, 42,3 s en total):

| Nodo | Duración |
|---|---|
| `extract_requirements` | 13,7 s |
| `classify_components` | 7,4 s |
| `search_budgets` | 9,2 s (7,7 s la primera búsqueda; las otras tres, unos 0,5 s cada una) |
| `generate_estimate` | 11,9 s |
| `validate_and_consolidate` y estado final | < 0,01 s |

Las tres llamadas al modelo concentran el 75 % del tiempo. En la búsqueda, casi todo el coste de la primera componente es la carga del modelo de reranking, que ocurre una sola vez por proceso. Con el modelo ya cargado, las cuatro búsquedas secuenciales suman unos 2 s.

## 8. Decisiones y problemas encontrados

- **El LLM elige, el código calcula.** `generate_estimate` pide al modelo posiciones de candidatos, no horas. El esquema de salida no tiene ningún campo de horas.
- **El nombre del componente no se muestra con su categoría entre paréntesis.** La primera ejecución real dejó todos los componentes en 0 h: al mostrarlos como `Componente (categoría)`, el modelo copió el paréntesis dentro del nombre y ninguna selección coincidía. Los tests con respuestas simuladas no podían detectarlo. Ahora la categoría va en otra línea y los nombres se comparan sin distinguir mayúsculas ni espacios.
- **El clasificador necesitó acotarse.** Sin restricciones generaba componentes duplicados ("sistema" y "API" del mismo núcleo) y uno que era el proyecto entero. Se añadieron dos reglas al prompt (no repetir un entregable; el proyecto en su conjunto no es un componente) y las ejecuciones pasaron de 5 componentes, con duplicado o inventado, a 4 estables. El total de la transcripción logística pasó de 678,4 h a un rango de 442,7–494,5 h.
- **Estado final en dos nodos terminales** en lugar de fijarlo dentro de `validate_and_consolidate`: la validación solo registra el resultado y la arista condicional decide.
- **Una búsqueda fallida no detiene la ejecución.** Se anota en `errors`, el componente queda sin referencias y la estimación termina en `needs_review`. No es manejo de errores avanzado (no hay reintentos ni fallback), solo evita perder el resto del trabajo.

## 9. Tests

Los tests nuevos (`tests/graph/`, sin red) cubren: el orden de los nodos; el cálculo desde las referencias elegidas y el redondeo; los dos destinos de la arista condicional; la acumulación de `budget_matches` y el orden secuencial de las búsquedas; fragmentos sin horas descartados; búsqueda fallida, posiciones inválidas, componente desconocido, selección sin candidatos y transcripción sin requisitos; aislamiento de hilos del checkpointer; el endpoint (200, 404, 422, 500, 502 y lectura por id); un span por nodo anidado bajo el de la ejecución; y la estructura de los prompts.

## 10. Limitaciones

- **Juicio de comparabilidad variable.** El selector a veces acepta analogías débiles. En la ejecución con `logistics_platform.txt`, la integración con SAP se apoyó en una sincronización de listados de reventa y en una integración FHIR, y el panel de analítica en un panel de equipos asistenciales. Es la misma limitación que se observó en el agente. Mitigarlo con un umbral de relevancia calibrado o con una verificación aparte queda como trabajo futuro.
- **Variación entre ejecuciones.** Con las mismas transcripciones, los totales cambian de una ejecución a otra (442,7 a 494,5 h en `complex.txt`), por el clasificador y por el selector.
- **Búsqueda secuencial.** Con el modelo de reranking cargado cuesta poco, pero crece linealmente con el número de componentes.
- **Sin reintentos, fallback, tiempos límite ni intervención humana.** Fuera del alcance actual.
