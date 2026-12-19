# Despliegue local con Docker Compose

Todo el sistema arranca con **un solo comando**, sin depender de lo que tengas instalado en tu
máquina ni de que recuerdes un orden de arranque.

## Qué se levanta

| Servicio | Qué es | Puerto en el host | Datos |
|---|---|---|---|
| `business-backend` | Cliente web (Streamlit): único punto de entrada público | **8501** | ninguno propio |
| `ai-service` | Servicio IA (FastAPI): estimación, recuperación, grafos y agentes | ninguno | ninguno propio |
| `vector-db` | Postgres 16 con la extensión pgvector | ninguno | volumen `postgres_data` |
| `redis` | Redis Stack: cachés exacta y semántica | ninguno | volumen `redis_data` |

```
host :8501
   │
   ▼
business-backend ──────► ai-service ──────► vector-db   (Postgres + pgvector)
  (Streamlit)    red      (FastAPI)   red └─► redis      (cachés)
               interna              interna
```

**La base vectorial y la relacional son el mismo contenedor.** pgvector es una extensión de
Postgres: los embeddings viven en una columna `vector` junto a las sesiones y los checkpoints de
los grafos. El cliente no tiene datos propios, así que no hay una segunda base relacional.

**La imagen pesa unas 2,3 GB.** `torch` llega como dependencia de `sentence-transformers`, y el
paquete de PyPI para Linux arrastra las librerías CUDA de NVIDIA y `triton` (unos 5 GB que un
servidor sin GPU no usa). `pyproject.toml` declara `torch` de forma directa y, solo en Linux, lo
toma del índice de PyTorch para CPU; en macOS y Windows se mantiene PyPI. Con eso la imagen pasó
de 10,2 GB a 2,26 GB, y el reranker sigue funcionando en CPU.

**Solo `business-backend` publica un puerto.** El servicio IA custodia la clave del LLM; si se
publicara, cualquiera que llegase a la máquina podría llamarlo saltándose el cliente. Además de no
estar publicado, exige un token de servicio (ver más abajo): son dos defensas distintas.

---

## Arranque

```bash
cp .env.example .env
# edita .env: pon OPENAI_API_KEY y genera el token con:  openssl rand -hex 32

docker compose build
docker compose up
```

La interfaz queda en <http://localhost:8501>. El primer arranque tarda varios minutos (descarga de
imágenes y construcción de la del proyecto); los siguientes son rápidos.

> **Nunca subas tu `.env`.** Está en `.gitignore`; lo que se versiona es `.env.example`, sin
> valores reales. Compose se niega a arrancar si falta `AI_SERVICE_TOKEN`.

> Si el `.env` ya existía y no termina en un salto de línea, añade el token con
> `printf '\nAI_SERVICE_TOKEN=%s\n' "$(openssl rand -hex 32)" >> .env`; con `echo` la línea se
> pegaría a la última variable.

Para cambiar el puerto público sin tocar ficheros: `BUSINESS_BACKEND_PORT=8600 docker compose up`.

---

## Las 5 comprobaciones

Las cinco se ejecutan de una vez con el script de verificación (necesita el puerto 8000 del host
libre; ver la comprobación 3):

```bash
docker compose up -d --build --wait
scripts/verify_compose.sh | tee docs/ejecucion-compose.txt
```

`--skip-estimate` omite la llamada al LLM (cuesta unos céntimos) y `--skip-restart` omite el
`down`/`up`. Cada comprobación, a mano:

### 1. Los servicios están arriba y sanos

```bash
docker compose ps
```

Los cuatro en `running` y con `(healthy)`. `business-backend` no arranca hasta que `ai-service`
está sano, y este espera a `vector-db` y `redis`: lo fuerza `depends_on` con
`condition: service_healthy`, que es la diferencia entre "el proceso existe" y "el proceso está
listo para trabajar".

El healthcheck del servicio IA llama a `/health`, que **no llama al LLM ni toca la base de datos**:
solo dice si el proceso está vivo. Si llamara al modelo, cada comprobación costaría tokens.

### 2. El backend de negocio responde desde el host

```bash
curl -I http://localhost:8501
```

`HTTP/1.1 200 OK`.

### 3. El servicio IA NO es accesible desde el host

```bash
curl --max-time 3 http://localhost:8000/health
# curl: (7) Failed to connect to localhost port 8000: Connection refused
```

Ese fallo es el resultado correcto: `ai-service` no declara `ports:`.
**Si responde, mira antes si tienes un `uv run uvicorn` local en el 8000**: contesta él, no el
contenedor.

Desde dentro de la red sí se alcanza, por **nombre de servicio**:

```bash
docker compose exec business-backend python -c \
  "import urllib.request; print(urllib.request.urlopen('http://ai-service:8000/health').read().decode())"
```

Dentro de un contenedor, `localhost` es ese mismo contenedor: `http://localhost:8000` desde
`business-backend` falla con "Connection refused".

Y cualquier otra ruta exige el token. Estar en la red interna **no** es una credencial: cualquier
otro contenedor de la red podría llamar al servicio.

| Llamada desde `business-backend` | Resultado |
|---|---|
| `/health`, `/docs` | 200 sin token |
| ruta protegida sin cabecera | 401 |
| ruta protegida con token incorrecto | 401 |
| ruta protegida con `X-Service-Token` correcto | pasa a la ruta |

### 4. Una estimación de extremo a extremo

Desde <http://localhost:8501>, pestaña de estimación con fuentes. El recorrido completo:

```
navegador → business-backend (Streamlit)
              → ai-service (FastAPI)          [con X-Service-Token]
                  → vector-db (pgvector)      [recuperación de presupuestos]
                  → redis                     [cachés]
              ← estimación con sus fuentes
```

Para verlo en los logs mientras ocurre: `docker compose logs -f ai-service`. El script
`verify_compose.sh` hace la misma llamada desde el contenedor del cliente.

La primera consulta que usa el reranker tarda más (descarga su modelo de Hugging Face): se guarda
en el volumen `hf_cache`, así que no se repite al recrear el contenedor.

### 5. Los datos sobreviven a un reinicio

```bash
docker compose down
docker compose up -d
docker compose ps
```

Todo vuelve sin pasos manuales. El corpus ingestado sigue ahí porque Postgres escribe en un
volumen con nombre (`postgres_data`), que `down` no borra.
**`docker compose down -v` sí lo borra**, y con el corpus eso significa volver a pagar los
embeddings.

---

## Cargar el corpus en un volumen nuevo

Un volumen recién creado tiene el esquema (el entrypoint migra al arrancar) pero ninguna fila.
Con el stack arriba:

```bash
docker compose exec ai-service python scripts/seed_corpus.py
docker compose exec ai-service python scripts/query_examples.py
```

Se usa `exec` y no `run`: dentro de `ai-service`, `localhost:8000` es el propio servidor, y el
token ya está en su entorno.

---

## Modo desarrollo

El compose estricto no publica puertos de depuración ni monta el código. Para trabajar en local:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up
```

| | Estricto | + override de desarrollo |
|---|---|---|
| Servicio IA en el host | no accesible | `localhost:8000` (y `/docs`) |
| Postgres | interno | `localhost:5433` |
| Redis | interno | `localhost:6379` |
| Código | dentro de la imagen | montado desde el host, con recarga |

Postgres se publica en el **5433**, no en el 5432: es habitual tener ya uno local en el 5432 y
acabar conectándose a la base equivocada. Usa el fichero estricto como referencia de "cómo va a
producción": el override publica cosas que allí serían un agujero.

---

## Las dos capas de defensa del servicio IA

| Capa | Dónde | Qué impide |
|---|---|---|
| No publicar el puerto | `docker-compose.yml` | que el host (o internet) llegue al servicio |
| Token `X-Service-Token` | `app/service_token.py` | que cualquier otro contenedor de la red lo use |

No son redundantes: el token **no** sustituye a no publicar el puerto, y no publicarlo no
sustituye al token. El middleware cubre toda la aplicación (no ruta por ruta), compara con
`secrets.compare_digest` y nunca escribe el valor en logs ni en respuestas.

**Un token vacío no puede pasar en silencio en Docker.** En local (`uv run uvicorn`) un token
vacío desactiva la comprobación, y avisa en el log: es cómodo para desarrollar y para los tests.
Pero la imagen activa `REQUIRE_SERVICE_TOKEN=true`, así que hay tres barreras:

1. Compose se niega a evaluar el fichero si falta `AI_SERVICE_TOKEN` (o está vacío).
2. El entrypoint de la imagen se niega a arrancar sin él, antes de tocar la base de datos; vale
   también para un `docker run` suelto, fuera de Compose.
3. La aplicación misma lanza un error al arrancar si se le exige el token y no lo tiene.

---

## Qué falta para producción de verdad

Esto deja el sistema **reproducible y con una frontera de seguridad**, no endurecido. Lo que queda,
dicho de forma explícita:

1. **Vulnerabilidades conocidas** en la imagen base y en dependencias, sin revisar.
2. **Secretos en `.env`.** Suficiente en local; en la nube van a un gestor de secretos.
3. **Sin TLS.** El tráfico entre contenedores va en claro por la red interna.
4. **El cliente no autentica a las personas.** El token protege la comunicación entre servicios, no
   quién usa la interfaz.
5. **Una réplica de cada servicio**, sin límites de recursos.
6. **Solo `/health` (vivo).** No hay una comprobación de "listo" que verifique las dependencias.

---

## Problemas conocidos

**`docker compose up` se niega a arrancar: "required variable AI_SERVICE_TOKEN is missing".**
Falta el token en `.env`. Es intencionado: un token vacío desactivaría la protección sin avisar.

**Todo da 401 con el stack "healthy".** El healthcheck usa `/health`, que está exento, así que
puede estar sano y aun así rechazar todo lo demás. Comprueba que el cliente y el servicio leen el
mismo valor: ambos lo toman del `.env` de la raíz.

**El puerto 8501 ya está ocupado.** Usa `BUSINESS_BACKEND_PORT=8600 docker compose up`.

**`scripts/verify_compose.sh` se detiene con "El puerto 8000 del host está ocupado".** Hay un
proceso local (normalmente un `uv run uvicorn`) escuchando en el 8000. Contestaría al `curl` de la
comprobación 3 y no se sabría si responde el contenedor o ese proceso, así que el script no da un
veredicto engañoso: se para y dice quién ocupa el puerto. Detén ese proceso y repite.

**El contenedor se detiene al arrancar con "AI_SERVICE_TOKEN no está definido".** La imagen exige
el token (`REQUIRE_SERVICE_TOKEN=true`). Pásalo con `-e AI_SERVICE_TOKEN=...` o define la variable
en `.env` si usas Compose.

**Contenedores o redes de una versión anterior del compose.**
`docker compose up --remove-orphans` elimina los de servicios que ya no existen. Los volúmenes se
conservan.

**Una variable vacía en `.env` (`CACHE_TTL_SECONDS=`).** No rompe nada: la configuración trata
las cadenas vacías como no definidas y usa el valor por defecto.

**Los tests fallan con 401.** Ocurre si `AI_SERVICE_TOKEN` está en el entorno y un test no lo
neutraliza; `tests/conftest.py` lo hace de forma automática para toda la suite.

**Una dependencia nueva no aparece en el contenedor.** Las dependencias van dentro de la imagen:
`docker compose build`.

**Cambié `VECTOR_DB_USER` o `VECTOR_DB_PASSWORD` y no surte efecto.** Postgres fija las
credenciales en el primer arranque del volumen. Cambiarlas después exige recrear el volumen (y
volver a ingestar el corpus) o cambiarlas dentro de la base.

---

## Comandos útiles

```bash
docker compose ps                          # estado y salud
docker compose logs -f ai-service          # logs de un servicio
docker compose exec vector-db psql -U estimator -d estimator
docker compose exec ai-service alembic current   # versión del esquema
docker compose down                        # parar (conserva los datos)
docker compose down -v                     # parar y BORRAR los volúmenes
```
