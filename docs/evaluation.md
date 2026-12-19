# Evaluación y monitorización

Un sistema que responde no es un sistema que responde bien. Hay dos instrumentos,
y miden cosas distintas:

| | Conjunto de referencia | Panel de monitorización |
|---|---|---|
| Pregunta | ¿Estima con acierto? ¿Se abstiene cuando debe? | ¿Cuánto tarda, cuánto cuesta, cuántas peticiones fallan? |
| Cuándo | Cuando lo lanzas tú (tras un cambio de prompt o de modelo) | Siempre, con tráfico real |
| Llama al modelo | Sí, con coste | No: lee lo que ya ocurrió |
| Dónde | `evals/run.py` | Pestaña **📊 Monitor** de Streamlit |

El `/health` del servicio no llama al modelo, y a propósito: que el proceso esté vivo no
dice nada de la calidad, y si lo hiciera cada comprobación costaría tokens.

---

## 1. El conjunto de referencia

[evals/golden_dataset.json](../evals/golden_dataset.json): 16 casos con la entrada y lo
que consideramos una respuesta razonable. **Son rangos, no cifras**: una estimación es un
intervalo, así que un caso pasa si el coste y la duración caen dentro del rango
aceptable, no si aciertan un número exacto.

| Tipo | Casos | Qué se comprueba |
|---|---|---|
| Estimación | 14 (web, móvil, herramienta interna, datos; perfiles ejecutivo, PM y desarrollador; un caso de plazo ajustado) | coste y duración en rango, número de fases, tecnologías y términos esperados, aritmética del esquema |
| Abstención | 2 (`case-005` vago, `case-006` adversarial) | el sistema declara el caso fuera de alcance, con coste 0, en lugar de inventar un número |

Los rangos se fijaron con los presupuestos históricos que hay en la base vectorial
(`data/budgets_sample.json`), no a ojo. Si cambias el corpus, revisa los rangos.

La recuperación se mide aparte con [evals/golden_set.json](../evals/golden_set.json)
(`scripts/golden_set_eval.py`: precisión@5 de cuatro configuraciones de búsqueda).

### Lanzarlo

```bash
# contra el servicio levantado con el override de desarrollo (publica el 8000)
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --wait
uv run python -m evals.run --http http://localhost:8000
```

Necesita `AI_SERVICE_TOKEN` en el `.env` (el script lo envía solo). **Llama al modelo de
verdad**: 16 casos cuestan unos céntimos. Por eso no corre en cada commit.

Opciones: `--limit N` para unos pocos casos (con `--no-save` si es una prueba),
`--mode acb` para el modo con crítico, `--output ruta.json` para elegir el destino.
Sin `--http` usa la aplicación en proceso, sin servidor.

### Leer el informe

Cada ejecución se guarda en `evals/reports/<fecha>-<modo>.json` y imprime:

| Métrica | Qué dice |
|---|---|
| `within_range_rate` | Fracción de estimaciones dentro del rango aceptable. Es la tasa de acierto. |
| `mean_absolute_error_eur` | Cuánto se desvía el coste del centro del rango. Dice cuánto falla, no solo si falla. |
| `abstention_correct` | Si el sistema se negó a estimar en **todos** los casos sin base. Es una señal de seguridad: un `False` significa que inventó una cifra donde debía callarse. |
| `mean_latency_ms`, `p95_latency_ms` | Tiempo por caso. |

Un caso que revienta al ejecutarse cuenta como fallo; no se descarta. Si en la carpeta
hay un informe anterior, el comando lo compara y escribe `REGRESIÓN ...` cuando la tasa de
acierto cae más de 10 puntos, la abstención deja de ser correcta o aparecen errores nuevos.
La latencia no se compara: depende de la máquina y de la red, y una alarma por ruido enseña
a ignorar las alarmas.

---

## 2. El panel

Con el stack arriba, <http://localhost:8501> → pestaña **📊 Monitor**.

Arriba, las tres señales sobre la ventana elegida (última hora, 24 h, 7 días, todo):

- **Latencia**, media y p95 (el 95 % de las peticiones tarda menos que esto: la media
  esconde las lentas, el p95 las enseña).
- **Coste por petición**, derivado de los tokens y del precio del proveedor.
- **Tasa de error**: proporción de respuestas distintas de 200.

Debajo, las series de latencia y coste de las últimas peticiones, el desglose por
endpoint y los tokens. Abajo del todo, el **último informe del conjunto de referencia**,
para ver calidad y operación en la misma pantalla.

Cómo interpretarlo: una latencia que sube sin que cambie el tráfico apunta al proveedor o
a la recuperación; un coste por petición que sube tras un cambio de prompt, a un prompt más
largo; errores 502/503 a límite de tasa o a una respuesta que no pasa la validación. El
panel no sabe si la estimación es buena: para eso, el conjunto de referencia.

### De dónde salen los datos

`RequestMetricsMiddleware` ([app/observability.py](../app/observability.py)) mide cada
petición de estimación y escribe una línea JSON con el endpoint, el estado, la latencia,
los tokens y el coste. `llm_service` suma tokens y coste en cada llamada al modelo; un
acierto de caché cuenta como cero tokens y cero coste, porque no hubo llamada. El mismo
evento sale por el log estructurado (`estimate_request`), así que cualquier herramienta que
ya ingiera los logs lo recibe.

Las líneas van a `METRICS_LOG_PATH` (en Docker, el volumen `metrics_data`, que sobrevive a
`docker compose down`). El panel las pide a `GET /metrics/summary`, que exige el token de
servicio como el resto. **El fichero no guarda el texto de las transcripciones**, solo cifras.

### Límites conocidos

- **Una sola réplica.** Un fichero local sirve con un servicio; con varios habría que moverlo
  a una base de datos o a un sistema de métricas.
- **Sin rotación.** El fichero crece sin límite y el resumen lo lee entero. Con miles de
  peticiones al día habría que rotarlo o agregar en la base.
- **El coste se deriva de los tokens**, no del importe que informa el proveedor. Con
  reintentos de validación los tokens suman todos los intentos y ese importe solo el
  último: medido, una petición de 29 920 tokens constaba como $0,0008 cuando eran $0,0060.
  Un modelo sin precio conocido cuenta como 0, no se inventa.
- **Las peticiones que fallan con 502 constan con 0 tokens y $0**, aunque el modelo se
  llamó (varias veces) antes de agotar los reintentos. El coste real es algo mayor que el
  del panel, y en una ejecución con muchos fallos la diferencia no es despreciable.
- **Un 400 de un guardrail cuenta como "error"** en la tasa de error (se define como "no
  200"), aunque sea una abstención correcta. Cada caso de abstención por guardrail suma uno.
- **La latencia del panel y la del informe no coinciden**, y es correcto: el informe
  descarta los casos que revientan y el panel mide también los 502, que tardan más porque
  agotan los reintentos (30-47 s). El panel enseña lo que vive el usuario.
- **La caché exacta falsea la latencia.** Una repetición idéntica responde en ~300 ms. Para
  una línea base limpia, vacía las claves `llm:*` de Redis antes de lanzar la evaluación.
- **No hay alertas.** El panel se mira; no avisa.
