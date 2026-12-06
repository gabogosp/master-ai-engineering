# Estimación multiagente: supervisor, agentes especializados y revisión humana

El flujo del grafo de estimación se reorganiza como un conjunto de agentes especializados coordinados por un supervisor, con un punto de intervención humana que pausa la ejecución cuando la estimación no es fiable y la reanuda con la decisión de una persona. Todo vive dentro del servicio IA, sobre las mismas piezas que ya existían: el estado tipado del grafo, el checkpointer de Postgres, el árbol de spans y las tres herramientas del agente (`search_budgets`, `calculate_estimate`, `validate_estimate`). No se añade infraestructura ni herramientas nuevas: las herramientas se reparten.

Hacia el exterior el contrato es el de siempre (transcripción de entrada, estimación y `status` de salida). Lo único nuevo para un cliente es que una ejecución puede quedar en pausa.

## 1. Por qué un supervisor

El grafo lineal sigue siendo la respuesta correcta mientras el orden de los pasos es fijo, y este flujo lo es. La reorganización se justifica por tres razones concretas, no por el número de nodos:

- **Privilegio mínimo.** Cada agente ve únicamente las herramientas que necesita; el extractor no tiene ninguna. Eso acota lo que puede salir mal y deja una tabla auditable de quién puede hacer qué.
- **Decisiones visibles.** Quién actúa a continuación deja de estar escrito en las aristas y pasa a decidirse a partir del estado, con el motivo en la traza y en el propio estado.
- **Pausa con contrato.** La intervención humana es un estado persistido en el checkpoint y una superficie HTTP, no un `if` improvisado.

El coste es real y se mide más abajo: cinco llamadas pequeñas al modelo por ejecución solo para enrutar.

## 2. Topología

```
                         ┌──────────────────────────────┐
                         ▼                              │
START → supervisor ──┬→ requirements_extractor ─────────┤
                     ├→ budget_searcher ────────────────┤   (cada agente devuelve
                     ├→ estimate_generator ─────────────┤    el control al supervisor)
                     ├→ coherence_validator ────────────┘
                     └→ human_review_gate → END          (cuando el supervisor decide "finish")
```

| Agente | Qué hace | Herramientas permitidas |
|---|---|---|
| `supervisor` | Lee un resumen del estado y decide el siguiente agente. Solo enruta. | ninguna |
| `requirements_extractor` | De la transcripción a los requisitos y a los componentes presupuestables. | ninguna (solo el modelo) |
| `budget_searcher` | Recupera referencias históricas, una búsqueda por componente. | `search_budgets` |
| `estimate_generator` | El modelo elige qué referencias son comparables; el código calcula las horas. | `calculate_estimate` |
| `coherence_validator` | Aplica las comprobaciones deterministas y calcula la confianza. | `validate_estimate` |
| `human_review_gate` | Pausa la ejecución si hace falta una persona y aplica su decisión. | ninguna |

Los agentes son funciones de estado a actualización parcial. Reutilizan las partes puras del grafo anterior (selección de referencias, cálculo del estimado, argumentos de validación), que se separaron en funciones compartidas: ambos flujos las componen y el grafo secuencial no cambia de comportamiento.

## 3. Estado compartido

`MultiAgentState` (`app/multiagent/state.py`) extiende `EstimationState`, así que `budget_matches` y `errors` conservan su acumulador. Los campos nuevos:

| Campo | Para qué | Reducer |
|---|---|---|
| `routing_history` | Una fila por decisión del supervisor: paso, agente elegido, motivo y quién decidió | con clave `(paso)` |
| `agent_contributions` | Rastro de auditoría: una fila por acción de un agente | con clave `(paso, agente, acción, huella)` |
| `supervisor_steps` | Contador de decisiones; lo escribe solo el supervisor | ninguno |
| `confidence`, `out_of_range`, `grounded_components` | Hechos que escribe el validador | ninguno |
| `needs_human_review`, `review_reasons`, `human_decision` | Los escribe la compuerta | ninguno |

Los dos acumuladores usan reducers con clave y no una simple concatenación. Al reanudar tras una pausa, LangGraph ejecuta de nuevo el nodo interrumpido desde su primera línea; con una concatenación cada pausa añadiría filas duplicadas, mientras que con clave una fila repetida reemplaza a la anterior. La clave de las acciones incluye una huella de los argumentos, porque un mismo agente llama a la misma herramienta varias veces en un paso (una búsqueda por componente) con argumentos distintos.

## 4. El supervisor

Está construido a mano con `StateGraph` y `Command(goto, update)`, sin `create_supervisor`, para que cada decisión sea código propio, aparezca en la traza y quede guardada en el estado.

El modelo propone el siguiente agente a partir de un resumen compacto del estado (qué existe, no qué dice). Tres frenos deterministas deciden si la propuesta se acepta:

1. **Tope de pasos** (`MULTIAGENT_MAX_STEPS`, 8). Es el límite duro frente a bucles y gasto.
2. **Guarda de legalidad.** Se rechaza un agente cuyas entradas no existen todavía o que ya actuó en esta ejecución. La comprobación de "ya actuó" se basa en el historial de enrutado y no en si hay salida: una búsqueda sin resultados deja `budget_matches` vacío, y comprobar la salida enviaría la ejecución de vuelta al buscador indefinidamente.
3. **Respaldo.** Si el modelo falla o propone algo ilegal, la escalera de dependencias elige al siguiente agente, de modo que la ejecución termina igualmente.

Cada fila de `routing_history` indica quién decidió: `llm` (la propuesta del modelo se aceptó), `fallback` (se corrigió o el modelo falló), `limit` (se agotó el tope) o `rules`. Con `MULTIAGENT_ROUTER=rules` se sigue la misma escalera sin llamar al modelo.

El supervisor no decide si hace falta revisión humana; eso corresponde a la compuerta.

## 5. Privilegios y auditoría

`app/multiagent/privilege.py` declara qué herramientas puede llamar cada agente y toda llamada pasa por `guarded_call`, que:

- comprueba la declaración antes de ejecutar; una llamada fuera de ella no llega a la herramienta, se devuelve un error recuperable (o se lanza `PrivilegeViolation` con `MULTIAGENT_PRIVILEGE_STRICT=true`) y se registra;
- ejecuta la herramienta y convierte un fallo en un resultado de error, para que una llamada fallida no hunda la ejecución;
- audita cada intento con `structlog`.

Todo evento `agent_action` lleva las mismas claves (`estimation_id`, `step`, `agent`, `action`, `tool`, `outcome`, `args_digest`, `result_summary`, `duration_ms`), así que una ejecución se reconstruye filtrando el log por `estimation_id`. Las llamadas denegadas emiten además `agent_privilege_denied` con nivel de error. Las acciones que usan el modelo sin herramienta (extraer, clasificar, elegir referencias) y la decisión de la persona también quedan en el rastro, para que no haya huecos. El mismo rastro se devuelve en la respuesta como `agent_contributions`, y las denegaciones como `privilege_violations`.

## 6. Revisión humana

El validador escribe hechos y la compuerta decide qué significan, de modo que los umbrales cambian por configuración sin tocar el validador.

**Confianza.** Es la proporción de componentes con alguna referencia, menos 0,1 por cada incidencia de la validación, acotada a [0, 1]. Un componente sin referencia cuenta dos veces a propósito: baja la proporción y, al costarse a 0 h, deja un hueco conocido en el total.

**La ejecución se pausa si se cumple alguna de estas condiciones:**

1. la confianza es inferior a `MULTIAGENT_CONFIDENCE_THRESHOLD` (0,6);
2. el estimado queda fuera del rango que implican sus referencias históricas;
3. hay más de `MULTIAGENT_MAX_UNBUDGETED` componentes (0) sin ninguna referencia; el motivo los nombra.

La decisión de pausar es una función pura del estado y `interrupt()` se llama antes de escribir nada: al reanudar, el nodo se ejecuta otra vez desde arriba y debe tomar la misma rama y no duplicar efectos.

`interrupt()` guarda la pregunta en el checkpoint de Postgres. El estado `awaiting_human_review` no se almacena: se deduce del snapshot (hay nodos pendientes y una interrupción abierta), porque mientras está en pausa el nodo está a medio ejecutar.

### Endpoints

| Método | Ruta | Qué hace |
|---|---|---|
| `POST` | `/estimate/agents` | Ejecuta hasta terminar o hasta la pausa. |
| `POST` | `/estimate/agents/{id}/resume` | Reanuda desde el checkpoint con la decisión. `404` si no existe, `409` si no está esperando revisión. |
| `GET` | `/estimate/agents/{id}` | Estado de una ejecución, incluida la revisión pendiente. Permite recuperar una pausa más tarde. |

Las ejecuciones usan el prefijo `agents:` en el `thread_id`. Los dos grafos comparten la tabla de checkpoints y, sin prefijo, un mismo identificador usado en ambos mezclaría dos estados incompatibles en un hilo.

```bash
# 1. Ejecutar; si no es fiable, la respuesta trae status "awaiting_human_review"
python3 -c "import json,sys; print(json.dumps({'transcript': open(sys.argv[1]).read()}))" \
  evals/multiagent/transcripts/orbita_edge_case.txt \
  | curl -X POST localhost:8000/estimate/agents -H "Content-Type: application/json" -d @-

# 2. Reanudar con la decisión: approve | adjust | reject
curl -X POST localhost:8000/estimate/agents/<estimation_id>/resume \
  -H "Content-Type: application/json" \
  -d '{"decision": "adjust", "component_hours": {"<componente>": 320}, "note": "horas fijadas tras revisar el SDK"}'
```

Una respuesta en pausa incluye `pending_review` (motivos, confianza, umbral y el estimado que se está revisando). Al reanudar:

- `approve` acepta el estimado tal como está.
- `adjust` sustituye las horas de los componentes indicados (se buscan por nombre sin distinguir mayúsculas), recalcula el total y marca esos componentes como ajustados por el revisor. Un nombre desconocido queda anotado en `errors`.
- `reject` termina con `status = "rejected"` y deja el estimado intacto, porque es la evidencia de lo que se revisó.

Si tras aprobar o ajustar queda algún componente sin referencia a 0 h, se anota en `errors` con sus nombres: la decisión es de la persona, pero debe quedar constancia de que acepta un hueco en el total.

## 7. Cómo ejecutarlo

```bash
# Servicio completo (los pasos de Docker son los habituales del proyecto)
docker compose up -d --build servicio_ia

# Una ejecución con traza en archivo: corre hasta la pausa, reanuda desde el checkpoint y escribe el informe
PYTHONPATH=. uv run python scripts/run_multiagent.py evals/multiagent/transcripts/orbita_edge_case.txt \
  --decision adjust --hours "QKD=320" --hours "HSM=180" \
  --note "horas fijadas tras revisar el SDK y la hoja de datos del HSM" \
  --out evals/multiagent/trace_orbita_edge_case.txt
```

`--hours` acepta un fragmento del nombre del componente, porque los nombres cambian entre ejecuciones. La pestaña "👥 Agentes y revisión humana" de Streamlit hace lo mismo desde la interfaz: ejecuta, muestra los motivos de la pausa y ofrece un formulario para aprobar, ajustar horas o rechazar.

## 8. Resultados

La transcripción de caso límite describe una plataforma de telemetría de estaciones terrenas con distribución cuántica de claves, una interfaz con un mainframe COBOL por un formato propietario sin documentar, un driver biométrico propio y un HSM. Nada de eso tiene precedente en el archivo de 15 presupuestos. La traza completa está en `evals/multiagent/trace_orbita_edge_case.txt`.

| Concepto | Valor |
|---|---|
| Componentes identificados | 6 |
| Con referencia | 3 |
| Estimado antes de la revisión | 575,0 h |
| Confianza | 0,20 (umbral 0,60) |
| Motivos de la pausa | confianza baja; 3 componentes sin precedente, costados a 0 h |
| Decisión | `adjust`: tres componentes con horas fijadas por el revisor (dos sin precedente y uno con referencia, que corrigió a la baja) |
| Total tras la revisión | 1016,5 h |
| `status` final | `validated` |
| Checkpoints en Postgres | 12 |

Tiempos de la traza (76 s en total):

| Fase | Duración |
|---|---|
| `requirements_extractor` | 21 s (extracción 5,8 s, clasificación 15,1 s) |
| `budget_searcher` | 22,5 s (la primera búsqueda, 19,8 s, incluye la carga del reranker en frío; las demás, unos 0,5 s) |
| `estimate_generator` | 20,9 s |
| `coherence_validator` | < 0,1 s |
| Cinco decisiones del supervisor | 10,9 s (1,6 a 3,2 s cada una), un 14 % del total |

En esta ejecución el revisor no tocó el componente de SOC 2, que quedó a 0 h; el sistema lo anotó en `errors` ("1 component(s) remain costed at 0 h after the review").

## 9. Decisiones y problemas encontrados

- **Los nodos no veían el estado extendido.** LangGraph deduce de la anotación de la función qué campos recibe un nodo. Reutilizar el envoltorio del grafo anterior, anotado con el estado base, hacía que el supervisor no viera `supervisor_steps`, `routing_history` ni `estimation_id` y la ejecución diera vueltas hasta el límite de recursión. El envoltorio del flujo multiagente se anota con el estado extendido.
- **La confianza no veía los huecos.** La primera versión penalizaba solo la proporción de componentes con referencia. Una ejecución con dos componentes sin precedente entre seis (QKD y el mainframe) alcanzó 0,67 y no se pausó. Ahora cada incidencia de la validación resta confianza.
- **La pausa dependía de cómo agrupara el modelo.** Con las mismas reglas, el clasificador devolvió entre 5 y 8 componentes según la ejecución, y en una de ellas fundió la parte de QKD en el componente de telemetría, que el modelo consideró comparable a una referencia MQTT. Ninguna confianza basada en proporciones es estable ante eso. La condición 3 se define por componentes sin referencia (con su nombre en el motivo) y no por una proporción.
- **Se descartó un umbral de distancia semántica.** Las distancias de recuperación separan en promedio lo conocido (0,45 a 0,60) de lo desconocido (0,68 a 0,83), pero se solapan en los extremos, y un umbral sobre 15 presupuestos sería frágil.
- **El depurador de Logfire ocultaba nombres legítimos.** Un componente llamado "Authentication..." aparecía como `[Scrubbed due to 'Auth']`. Se permite solo esa coincidencia; `password`, `secret`, `token` y similares siguen ocultándose.
- **El supervisor usa el modelo.** Para un flujo de orden fijo equivale a una arista condicional cara, con una llamada de más por paso. Se mantiene porque las decisiones quedan razonadas en la traza y porque los frenos hacen que un fallo del modelo no cambie el resultado; `MULTIAGENT_ROUTER=rules` lo desactiva.

## 10. Interfaz

La pestaña "👥 Agentes y revisión humana" muestra el diagrama del supervisor, un selector con el caso límite y dos ejemplos más, el resultado (estado, confianza, componentes, decisiones del supervisor, auditoría y violaciones de privilegio) y, cuando hay pausa, el formulario de revisión. Solo se envían como ajuste las horas que el revisor cambió. Un segundo formulario recupera una ejecución por su identificador, por ejemplo una que quedó en pausa.

## 11. Tests

`tests/multiagent/` (sin red ni base de datos; `InMemorySaver` y un cliente simulado que sirve las decisiones del supervisor desde una cola):

- **Supervisor:** enrutado según el modelo con una fila por decisión; propuesta ilegal sustituida; un agente nunca se despacha dos veces; modelo caído; tope de pasos; modo de reglas sin llamadas al modelo; una búsqueda sin resultados no bloquea la generación.
- **Privilegios:** tabla declarada, llamada permitida y auditada, llamada denegada que no llega a la herramienta, agentes sin herramientas, modo estricto, herramienta que falla, huella estable de los argumentos.
- **Compuerta:** cada condición de pausa, umbrales configurables, `approve`/`adjust`/`reject`, recálculo del total, componente a 0 h tras la revisión, fórmula de confianza.
- **Flujo completo:** ejecución fiable sin pausa; pausa persistida en el checkpoint; reanudación con otra instancia del grafo sobre el mismo checkpointer; sin filas duplicadas tras reanudar; el extractor sin herramientas; el enrutado en las trazas.
- **Endpoints:** respuesta con `awaiting_human_review`, reanudación, lectura posterior, `404`, `409`, `422`, `502` y `500`.
- **Interfaz:** pausa y motivos, formulario de revisión, decisiones enviadas, recuperación por identificador.

## 12. Limitaciones

- La confianza es una heurística sobre el propio estimado y sobre qué referencias eligió el modelo; no mide la calidad de la recuperación.
- El número de componentes y el total varían entre ejecuciones (en esta transcripción entre 5 y 8 componentes). La pausa es estable porque depende de los huecos, no de la cifra.
- Tras un `adjust` la validación guardada sigue siendo la que vieron los agentes; no se vuelve a ejecutar sobre las horas del revisor.
- La búsqueda sigue siendo secuencial y no hay reintentos ni tiempos límite en los nodos con modelo.
- Un nombre de componente que el revisor escriba mal en un ajuste se ignora y se anota en `errors`.
- Un solo revisor y una sola pausa por ejecución; no hay asignación de revisores ni caducidad de las pausas.
