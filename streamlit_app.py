import time
from pathlib import Path

import httpx
import streamlit as st

from app.config import settings
from app.graph.diagram import graph_diagram
from app.multiagent.diagram import agents_diagram
from app.prompts.loader import render_estimation_prompt
from app.schemas import DetailLevel, EstimationRequest, OutputFormat, ProjectType
from app.service_token import service_headers

PROMPT_VERSIONS = ["v1", "v2"]
MAX_REFERENCE_PROJECTS = 2

st.set_page_config(page_title="Estimador CAG", page_icon="📋")
st.title("📋 Estimador de Proyectos")


def call_estimate(payload: dict, prompt_version: str) -> dict:
    """POST bloqueante a /api/v1/estimate. La respuesta ya no es texto libre
    sino un EstimationResult estructurado (ver app.schemas) -- Instructor
    valida la forma contra el modelo antes de devolverla, lo que a su vez
    hace que no se pueda transmitir en streaming token por token."""
    url = f"{settings.backend_url}/api/v1/estimate"
    with httpx.Client(headers=service_headers(), timeout=httpx.Timeout(120.0)) as client:
        response = client.post(url, json=payload, params={"prompt_version": prompt_version})

    if response.status_code != 200:
        detail = response.text
        if "application/json" in response.headers.get("content-type", ""):
            detail = response.json().get("detail", detail)
        raise RuntimeError(f"Error {response.status_code}: {detail}")

    return response.json()


def call_session_estimate(session_id: str, transcript: str, uploaded_files: list) -> dict:
    """POST bloqueante multipart/form-data a /api/v1/sessions/{id}/estimate."""
    url = f"{settings.backend_url}/api/v1/sessions/{session_id}/estimate"
    files = [
        ("attachments", (f.name, f.getvalue(), f.type or "application/octet-stream"))
        for f in uploaded_files
    ]
    with httpx.Client(headers=service_headers(), timeout=httpx.Timeout(120.0)) as client:
        response = client.post(url, data={"transcript": transcript}, files=files or None)

    if response.status_code != 200:
        detail = response.text
        if "application/json" in response.headers.get("content-type", ""):
            detail = response.json().get("detail", detail)
        raise RuntimeError(f"Error {response.status_code}: {detail}")

    return response.json()


def format_estimation_markdown(result: dict) -> str:
    """Convierte un EstimationResult (dict) en un bloque markdown único:
    summary, una fase por bullet (con su propio summary) y los totales. Se
    guarda como texto plano en el historial de conversación, así el replay
    de mensajes (st.markdown sobre el string guardado) no necesita conocer
    la forma estructurada."""
    lines = [result["summary"], ""]
    for phase in result["phases"]:
        lines.append(
            f"- **{phase['name']}** — {phase['duration_weeks']} semana(s), "
            f"{phase['cost_eur']:,} EUR: {phase['summary']}"
        )
    lines.append("")
    lines.append(
        f"**Total:** {result['total_duration_weeks']} semana(s) · "
        f"{result['total_cost_eur']:,} EUR · Confianza: {result['confidence_pct']}%"
    )
    return "\n".join(lines)


def render_metrics(placeholder, metrics: dict | None):
    if not metrics:
        placeholder.info("Aún no se ha generado ninguna estimación.")
        return
    with placeholder.container():
        if metrics.get("error"):
            st.error(metrics["error"])
            return
        st.markdown(
            f"**Modelo:** `{metrics.get('model', '?')}` · "
            f"**Proveedor:** `{metrics.get('provider', '?')}` · "
            f"**Prompt:** `{metrics.get('prompt_version', '?')}`"
        )
        col1, col2 = st.columns(2)
        col1.metric("Tokens Entrada", metrics.get("input_tokens", 0))
        col2.metric("Tokens Salida", metrics.get("output_tokens", 0))
        st.metric("Tiempo de respuesta", f"{metrics.get('elapsed_time', 0)} s")


def render_prompt_preview(placeholder, system_prompt: str | None, prompt_version: str | None):
    if not system_prompt:
        placeholder.info("Generá una estimación para ver el system prompt utilizado.")
        return
    with placeholder.container():
        st.caption(f"System prompt de la última estimación (versión `{prompt_version}`).")
        with st.expander("Ver system prompt"):
            st.text(system_prompt)


def create_conversation_session() -> str:
    url = f"{settings.backend_url}/api/v1/sessions"
    with httpx.Client(headers=service_headers(), timeout=httpx.Timeout(30.0)) as client:
        response = client.post(url)
    response.raise_for_status()
    return response.json()["session_id"]


def render_project_metadata(placeholder, metadata: dict | None, history_turns: int | None):
    with placeholder.container():
        if not metadata or not any(metadata.values()):
            st.info("Todavía no se conoce ningún dato del proyecto.")
        else:
            st.markdown(f"**Nombre del proyecto:** {metadata.get('project_name') or '—'}")
            st.markdown(f"**Equipo asumido:** {metadata.get('assumed_team_size') or '—'}")
            techs = metadata.get("mentioned_technologies") or []
            st.markdown(f"**Tecnologías mencionadas:** {', '.join(techs) if techs else '—'}")
            st.markdown(f"**Alcance acordado:** {metadata.get('agreed_scope') or '—'}")
        st.caption(
            f"Turnos en la ventana deslizante: {history_turns if history_turns is not None else 0} "
            f"(máx. {MAX_CONVERSATION_TURNS_HINT})"
        )


MAX_CONVERSATION_TURNS_HINT = 6  # debe coincidir con settings.max_conversation_turns

CITATION_STATUS_LABELS = {
    "grounded": "✅ Fundamentada",
    "dangling_citation": "⚠️ Cita inválida",
    "insufficient_data": "➖ Sin datos suficientes",
}
SEARCH_MODE_LABELS = {"hybrid": "Híbrida (recomendada)", "vector": "Solo vectorial"}
MIN_GROUNDED_QUERY_CHARS = 20


def call_grounded_estimate(payload: dict) -> dict:
    """POST bloqueante a /estimate/grounded. Es una ruta de primer nivel: no
    cuelga de /api/v1 como las estimaciones originales."""
    url = f"{settings.backend_url}/estimate/grounded"
    try:
        with httpx.Client(headers=service_headers(), timeout=httpx.Timeout(120.0)) as client:
            response = client.post(url, json=payload)
    except httpx.RequestError as exc:
        raise RuntimeError(f"No se pudo conectar con el servicio: {exc}") from exc

    if response.status_code != 200:
        detail = response.text
        if "application/json" in response.headers.get("content-type", ""):
            detail = response.json().get("detail", detail)
        raise RuntimeError(f"Error {response.status_code}: {detail}")

    return response.json()


def render_grounded_result(body: dict) -> None:
    """Muestra la estimación con fuentes: totales, estado de cada línea y,
    por componente, la evidencia citada junto al texto real del fragmento
    histórico, para que quien la lea pueda comprobar la cita por sí mismo."""
    estimate = body["estimate"]
    verdicts = body["citation_report"]["verdicts"]
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in body["retrieved_chunks"]}
    counts = {
        status: sum(1 for verdict in verdicts if verdict["status"] == status)
        for status in CITATION_STATUS_LABELS
    }

    st.markdown(estimate["summary"])

    cols = st.columns(4)
    cols[0].metric("Horas verificadas", f"{body['verified_hours']:g}")
    for col, status in zip(cols[1:], CITATION_STATUS_LABELS, strict=True):
        col.metric(CITATION_STATUS_LABELS[status], counts[status])

    if not body["retrieved_chunks"]:
        st.warning("No se recuperó ningún fragmento histórico: no hay base para estimar.")
    if counts["dangling_citation"]:
        st.error(
            f"{counts['dangling_citation']} línea(s) citan fuentes que no existen en el "
            "contexto recuperado. Sus horas no cuentan como verificadas."
        )
    if body["claimed_hours"] != body["verified_hours"]:
        st.warning(
            f"El modelo declaró {body['claimed_hours']:g} h, pero solo "
            f"{body['verified_hours']:g} h tienen citas verificadas."
        )
    if body["corrected_after_dangling"]:
        st.info("El modelo citó una fuente inexistente y se le pidió corregirla con un reintento.")

    st.dataframe(
        [
            {
                "Componente": line["component"],
                "Horas": line["hours"],
                "Estado": CITATION_STATUS_LABELS[verdict["status"]],
                "Fuentes": ", ".join(
                    f"chunk {source['chunk_id']} ({source['document_id']})"
                    for source in line["sources"]
                )
                or "—",
            }
            for line, verdict in zip(estimate["lines"], verdicts, strict=True)
        ],
        hide_index=True,
        width="stretch",
    )

    if estimate["lines"]:
        st.markdown("**Detalle por componente** (abrí cada uno para ver su evidencia)")
    for line, verdict in zip(estimate["lines"], verdicts, strict=True):
        label = (
            f"{CITATION_STATUS_LABELS[verdict['status']]} · "
            f"{line['component']} · {line['hours']:g} h"
        )
        with st.expander(label):
            st.markdown(line["rationale"])
            for source in line["sources"]:
                st.markdown(
                    f"**Fuente:** fragmento `{source['chunk_id']}` del presupuesto "
                    f"`{source['document_id']}`"
                )
                st.markdown(f"**Evidencia citada:** “{source['evidence']}”")
                chunk = chunks_by_id.get(source["chunk_id"])
                if chunk is None:
                    st.error("Ese fragmento no existe en el contexto recuperado: la cita es inválida.")
                else:
                    st.caption("Texto real del fragmento citado:")
                    st.code(chunk["content"], language=None, wrap_lines=True)

    with st.expander(f"📚 Contexto recuperado ({len(body['retrieved_chunks'])} fragmentos)"):
        for chunk in body["retrieved_chunks"]:
            st.markdown(f"**Fragmento `{chunk['chunk_id']}`** · presupuesto `{chunk['document_id']}`")
            st.code(chunk["content"], language=None, wrap_lines=True)

    st.caption(f"Identificador de la petición (para buscarla en los logs): `{body['request_id']}`")


AGENT_STOP_LABELS = {
    "completed": "Terminó por sí solo",
    "max_iterations": "Alcanzó el tope de iteraciones",
}
AGENT_MODELS = ["gpt-5", "gpt-5-mini"]
AGENT_EFFORTS = ["minimal", "low", "medium", "high"]
MIN_AGENT_TRANSCRIPT_CHARS = 50
AGENT_TIMEOUT_SECONDS = 600.0
AGENT_SAMPLES_DIR = Path(__file__).parent / "evals" / "agent" / "transcripts"
AGENT_SAMPLES = {
    "— Escribir o pegar una transcripción —": None,
    "Ejemplo simple (1 componente)": "simple.txt",
    "Ejemplo complejo (varios componentes)": "complex.txt",
}


def load_agent_sample() -> None:
    """Callback of the sample selector: copies the chosen transcript into the
    text box. If the file is unavailable, the text is left as it is."""
    filename = AGENT_SAMPLES.get(st.session_state.get("agent_sample"))
    if filename is None:
        return
    try:
        st.session_state.agent_transcript = (AGENT_SAMPLES_DIR / filename).read_text(encoding="utf-8")
    except OSError:
        pass


def call_agent_estimate(payload: dict) -> dict:
    """Blocking POST to /estimate/agent (a top-level route). The agent chains
    several model calls, so the timeout is much longer than in the other tabs."""
    url = f"{settings.backend_url}/estimate/agent"
    try:
        with httpx.Client(headers=service_headers(), timeout=httpx.Timeout(AGENT_TIMEOUT_SECONDS)) as client:
            response = client.post(url, json=payload)
    except httpx.RequestError as exc:
        raise RuntimeError(f"No se pudo conectar con el servicio: {exc}") from exc

    if response.status_code != 200:
        detail = response.text
        if "application/json" in response.headers.get("content-type", ""):
            detail = response.json().get("detail", detail)
        raise RuntimeError(f"Error {response.status_code}: {detail}")

    return response.json()


def render_agent_result(body: dict) -> None:
    """Shows the agent's estimate: totals, hours per component with their
    references, assumptions and the step-by-step trace (reasoning, action and
    observation of each decision)."""
    result = body["result"]
    estimate = result["estimate"]
    components = estimate["components"]
    unbudgeted = [c["name"] for c in components if not c["has_references"]]

    st.markdown(estimate["summary"])

    cols = st.columns(4)
    cols[0].metric("Total estimado (h)", f"{result['total_hours']:g}")
    cols[1].metric("Iteraciones", result["iterations"])
    cols[2].metric("Búsquedas", result["search_calls"])
    cols[3].metric("Componentes sin referencia", len(unbudgeted))
    st.caption(
        f"{AGENT_STOP_LABELS.get(result['stopped_reason'], result['stopped_reason'])} · "
        f"modelo {result['model']} · {result['input_tokens']:,} tokens de entrada, "
        f"{result['output_tokens']:,} de salida"
    )

    if result["stopped_reason"] != "completed":
        st.warning(
            "El agente alcanzó el tope de iteraciones antes de terminar: la estimación "
            "se construyó con lo reunido hasta ese punto."
        )
    if result["consistent_with_calculation"] is False:
        st.warning(
            "Las horas finales no coinciden con el último cálculo del agente. "
            "Revisa el detalle antes de usar el total."
        )
    if unbudgeted:
        st.info(
            "Sin referencia comparable en el archivo histórico: "
            + ", ".join(unbudgeted)
            + ". Se cuentan como 0 horas, así que el total es un mínimo."
        )

    st.dataframe(
        [
            {
                "Componente": component["name"],
                "Horas": component["hours"],
                "Referencias": ", ".join(component["reference_budget_ids"]) or "—",
                "Estado": "✅ Con referencia" if component["has_references"] else "➖ Sin referencia",
            }
            for component in components
        ],
        hide_index=True,
        width="stretch",
    )

    for component in components:
        with st.expander(f"{component['name']} · {component['hours']:g} h"):
            st.markdown(component["rationale"])

    if estimate["assumptions"]:
        st.markdown("**Supuestos y avisos**")
        for assumption in estimate["assumptions"]:
            st.markdown(f"- {assumption}")

    steps = result["trace"]["steps"]
    st.subheader(f"Traza del agente ({len(steps)} pasos)")
    for step in steps:
        with st.expander(f"Paso {step['index']} · {step['action'].split('(')[0]}"):
            st.markdown("**Razonamiento**")
            st.markdown(step["reasoning"])
            st.markdown("**Acción**")
            st.code(step["action"], language=None, wrap_lines=True)
            st.markdown("**Observación**")
            st.code(step["observation"], language=None, wrap_lines=True)

    with st.expander("📄 Traza completa en texto"):
        st.code(body["rendered_trace"], language=None, wrap_lines=True)


GRAPH_STATUS_LABELS = {
    "validated": "✅ Estimación validada",
    "needs_review": "⚠️ Requiere revisión",
}
GRAPH_TIMEOUT_SECONDS = 600.0
GRAPH_SAMPLES_DIR = Path(__file__).parent / "evals" / "agent" / "transcripts"
GRAPH_SAMPLES = {
    "— Escribir o pegar una transcripción —": None,
    "Ejemplo simple (1 componente)": "simple.txt",
    "Ejemplo complejo: reparto y SAP": "complex.txt",
    "Ejemplo complejo: plataforma logística": "logistics_platform.txt",
}
def load_graph_sample() -> None:
    """Callback of the sample selector: copies the chosen transcript into the
    text box. If the file is unavailable, the text is left as it is."""
    filename = GRAPH_SAMPLES.get(st.session_state.get("graph_sample"))
    if filename is None:
        return
    try:
        st.session_state.graph_transcript = (GRAPH_SAMPLES_DIR / filename).read_text(encoding="utf-8")
    except OSError:
        pass


def _backend_request(method: str, path: str, **kwargs) -> dict:
    """Blocking call to a top-level route of the service; failures become
    RuntimeError with a message ready to show."""
    url = f"{settings.backend_url}{path}"
    try:
        with httpx.Client(headers=service_headers(), timeout=httpx.Timeout(GRAPH_TIMEOUT_SECONDS)) as client:
            response = client.request(method, url, **kwargs)
    except httpx.RequestError as exc:
        raise RuntimeError(f"No se pudo conectar con el servicio: {exc}") from exc

    if response.status_code != 200:
        detail = response.text
        if "application/json" in response.headers.get("content-type", ""):
            detail = response.json().get("detail", detail)
        raise RuntimeError(f"Error {response.status_code}: {detail}")
    return response.json()


def call_graph_estimate(payload: dict) -> dict:
    """POST /estimate/graph. The graph chains three model calls, so the timeout
    is as long as the agent's."""
    return _backend_request("POST", "/estimate/graph", json=payload)


def fetch_graph_state(estimation_id: str) -> dict:
    """GET /estimate/graph/{id}: the state checkpointed in Postgres."""
    return _backend_request("GET", f"/estimate/graph/{estimation_id.strip()}")


def render_graph_result(body: dict) -> None:
    """Shows the graph's estimate: status and path taken, totals, hours per
    component with their references, validation issues and assumptions."""
    estimate = body["estimate"]
    components = estimate["components"]
    unbudgeted = estimate["unbudgeted_components"]
    issues = body["validation"]["issues"]

    if body["status"] == "validated":
        st.success(GRAPH_STATUS_LABELS["validated"])
    else:
        st.warning(
            f"{GRAPH_STATUS_LABELS['needs_review']}: la validación encontró "
            f"{len(issues)} {'problema' if len(issues) == 1 else 'problemas'}."
        )

    cols = st.columns(4)
    cols[0].metric("Total estimado (h)", f"{estimate['total_hours']:g}")
    cols[1].metric("Requisitos", len(body["requirements"]))
    cols[2].metric("Componentes", len(components))
    cols[3].metric("Componentes sin referencia", len(unbudgeted))
    st.caption(f"Identificador de la ejecución (thread_id): `{body['estimation_id']}`")

    st.markdown("**Recorrido del grafo**")
    st.graphviz_chart(graph_diagram(body["status"]), width="stretch")

    if unbudgeted:
        st.info(
            "Sin referencia comparable en el archivo histórico: "
            + ", ".join(unbudgeted)
            + ". Se cuentan como 0 horas, así que el total es un mínimo."
        )

    st.dataframe(
        [
            {
                "Componente": component["name"],
                "Categoría": component["category"],
                "Horas": component["hours"],
                "Referencias": ", ".join(component["reference_budget_ids"]) or "—",
                "Estado": "✅ Con referencia" if component["has_references"] else "➖ Sin referencia",
            }
            for component in components
        ],
        hide_index=True,
        width="stretch",
    )
    for component in components:
        with st.expander(f"{component['name']} · {component['hours']:g} h"):
            st.markdown(component["rationale"])

    if issues:
        st.markdown("**Problemas de la validación**")
        for issue in issues:
            where = f"{issue['component']}: " if issue["component"] else ""
            st.markdown(f"- `{issue['code']}` · {where}{issue['message']}")
    if body["errors"]:
        st.markdown("**Avisos durante la ejecución**")
        for error in body["errors"]:
            st.markdown(f"- {error}")
    if estimate["assumptions"]:
        st.markdown("**Supuestos**")
        for assumption in estimate["assumptions"]:
            st.markdown(f"- {assumption}")

    with st.expander(f"Requisitos extraídos ({len(body['requirements'])})"):
        for requirement in body["requirements"]:
            st.markdown(f"- {requirement}")


def render_graph_state(state: dict) -> None:
    """Shows what Postgres kept for one execution."""
    values = state["values"]
    cols = st.columns(4)
    cols[0].metric("Estado final", GRAPH_STATUS_LABELS.get(values.get("status"), values.get("status") or "—"))
    cols[1].metric("Nodos pendientes", len(state["next_nodes"]))
    cols[2].metric("Referencias acumuladas", len(values.get("budget_matches", [])))
    cols[3].metric("Avisos acumulados", len(values.get("errors", [])))
    with st.expander("Estado completo guardado (JSON)"):
        st.json(values, expanded=False)


AGENTS_STATUS_LABELS = {
    "awaiting_human_review": "⏸️ En pausa: requiere revisión humana",
    "validated": "✅ Estimación validada",
    "needs_review": "⚠️ Requiere revisión",
    "rejected": "⛔ Estimación rechazada",
}
AGENTS_DECISIONS = {"Aprobar": "approve", "Ajustar horas": "adjust", "Rechazar": "reject"}
AGENTS_SAMPLES_DIR = Path(__file__).parent / "evals"
AGENTS_SAMPLES = {
    "— Escribir o pegar una transcripción —": None,
    "Caso límite sin precedente (se espera una pausa)": "multiagent/transcripts/orbita_edge_case.txt",
    "Ejemplo simple (1 componente)": "agent/transcripts/simple.txt",
    "Ejemplo complejo: reparto y SAP": "agent/transcripts/complex.txt",
}


def load_agents_sample() -> None:
    """Callback of the sample selector: copies the chosen transcript into the
    text box. If the file is unavailable, the text is left as it is."""
    filename = AGENTS_SAMPLES.get(st.session_state.get("agents_sample"))
    if filename is None:
        return
    try:
        st.session_state.agents_transcript = (AGENTS_SAMPLES_DIR / filename).read_text(encoding="utf-8")
    except OSError:
        pass


def call_agents_estimate(payload: dict) -> dict:
    """POST /estimate/agents: runs until the estimate is done or a person must review it."""
    return _backend_request("POST", "/estimate/agents", json=payload)


def call_agents_resume(estimation_id: str, decision: dict) -> dict:
    """POST /estimate/agents/{id}/resume: continues a paused run from its checkpoint."""
    return _backend_request("POST", f"/estimate/agents/{estimation_id}/resume", json=decision)


def fetch_agents_run(estimation_id: str) -> dict:
    """GET /estimate/agents/{id}: current state of a run, including a pending review."""
    return _backend_request("GET", f"/estimate/agents/{estimation_id.strip()}")


def render_agents_result(body: dict) -> None:
    """Shows the outcome of the agents: status, the pending review if any, the
    estimate per component, the supervisor's routing and the audit trail."""
    status = body["status"]
    estimate = body["estimate"] or {"components": [], "total_hours": 0, "unbudgeted_components": [], "assumptions": []}
    label = AGENTS_STATUS_LABELS.get(status, status)
    if status == "awaiting_human_review":
        st.warning(label)
        review = body["pending_review"]
        st.markdown("**Motivos de la pausa**")
        for reason in review["reasons"]:
            st.markdown(f"- {reason}")
    elif status == "validated":
        st.success(label)
    elif status == "rejected":
        st.error(label)
    else:
        st.warning(label)

    cols = st.columns(4)
    cols[0].metric("Total estimado (h)", f"{estimate['total_hours']:g}")
    confidence = body["confidence"]
    cols[1].metric("Confianza", "—" if confidence is None else f"{confidence:.2f}")
    cols[2].metric("Componentes", len(estimate["components"]))
    cols[3].metric("Sin referencia", len(estimate["unbudgeted_components"]))
    st.caption(f"Identificador de la ejecución: `{body['estimation_id']}`")

    st.markdown("**Recorrido**")
    st.graphviz_chart(agents_diagram(status), width="stretch")

    if estimate["components"]:
        st.dataframe(
            [
                {
                    "Componente": component["name"],
                    "Categoría": component["category"],
                    "Horas": component["hours"],
                    "Referencias": ", ".join(component["reference_budget_ids"]) or "—",
                    "Estado": (
                        "✏️ Ajustado por el revisor"
                        if component.get("adjusted_by_human")
                        else "✅ Con referencia" if component["has_references"] else "➖ Sin referencia"
                    ),
                }
                for component in estimate["components"]
            ],
            hide_index=True,
            width="stretch",
        )
    decision = body["human_decision"]
    if decision:
        st.info(f"Decisión del revisor: **{decision['decision']}**" + (f" · {decision['note']}" if decision.get("note") else ""))
    for error in body["errors"]:
        st.markdown(f"- ⚠️ {error}")

    st.markdown("**Decisiones del supervisor**")
    st.dataframe(
        [
            {"Paso": row["step"], "Siguiente": row["next_agent"], "Decidió": row["source"], "Motivo": row["reason"]}
            for row in body["routing_history"]
        ],
        hide_index=True,
        width="stretch",
    )
    if body["privilege_violations"]:
        st.error(f"{len(body['privilege_violations'])} llamada(s) a tools fuera del privilegio declarado.")
    with st.expander(f"Auditoría de acciones ({len(body['agent_contributions'])})"):
        st.dataframe(
            [
                {
                    "Paso": row["step"],
                    "Agente": row["agent"],
                    "Acción": row["action"],
                    "Resultado": row["outcome"],
                    "Resumen": row["summary"],
                    "ms": row["duration_ms"],
                }
                for row in body["agent_contributions"]
            ],
            hide_index=True,
            width="stretch",
        )


def build_review_decision(action: str, original: list[dict], hours: dict[str, float], note: str) -> dict:
    """The payload of the resume call. Only the components whose hours the
    reviewer actually changed are sent as adjustments."""
    decision = AGENTS_DECISIONS[action]
    changed = {}
    if decision == "adjust":
        current = {component["name"]: component["hours"] for component in original}
        changed = {name: value for name, value in hours.items() if value != current.get(name)}
    return {"decision": decision, "component_hours": changed, "note": note.strip()}


# --- Panel de monitorización ---
EVAL_REPORTS_DIR = Path(__file__).parent / "evals" / "reports"
MONITOR_WINDOWS = {"Última hora": 60, "Últimas 24 horas": 1440, "Últimos 7 días": 10080, "Todo": None}


def fetch_metrics_summary(window_minutes: int | None) -> dict:
    params = {"window_minutes": window_minutes} if window_minutes else {}
    return _backend_request("GET", "/metrics/summary", params=params)


def latest_eval_report() -> dict | None:
    """El informe más reciente del conjunto de referencia (evals/run.py)."""
    import json

    try:
        files = sorted(EVAL_REPORTS_DIR.glob("*.json"))
        return json.loads(files[-1].read_text(encoding="utf-8")) if files else None
    except (OSError, ValueError):
        return None


def render_monitor() -> None:
    import pandas as pd

    st.caption(
        "Lo que ocurre en producción, petición a petición. Mide cuánto tarda, cuánto cuesta y cuántas "
        "fallan; **no** mide si la estimación es buena: eso lo hace el conjunto de referencia (abajo)."
    )
    window_label = st.selectbox("Ventana", list(MONITOR_WINDOWS), index=1, key="monitor_window")
    if st.button("Actualizar", key="monitor_refresh"):
        st.rerun()

    try:
        summary = fetch_metrics_summary(MONITOR_WINDOWS[window_label])
    except RuntimeError as exc:
        st.error(str(exc))
        summary = None

    if summary is not None and summary["requests"] == 0:
        st.info("Todavía no hay peticiones de estimación en esta ventana.")
    elif summary is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Peticiones", summary["requests"])
        c2.metric("Tasa de error", f"{summary['error_rate']:.1%}", help="Proporción de respuestas distintas de 200.")
        c3.metric("Latencia media / p95", f"{summary['latency_ms']['mean']:.0f} / {summary['latency_ms']['p95']:.0f} ms")
        c4.metric("Coste por petición", f"${summary['cost_usd']['mean_per_request']:.4f}", help=f"Total en la ventana: ${summary['cost_usd']['total']:.4f}")

        recent = pd.DataFrame(summary["recent"])
        recent["timestamp"] = pd.to_datetime(recent["timestamp"])
        recent = recent.set_index("timestamp")
        left, right = st.columns(2)
        left.markdown("**Latencia por petición (ms)**")
        left.line_chart(recent["latency_ms"])
        right.markdown("**Coste por petición (USD)**")
        right.line_chart(recent["estimated_cost_usd"])

        st.markdown("**Por endpoint**")
        st.dataframe(
            pd.DataFrame(summary["by_endpoint"]).rename(
                columns={"endpoint": "Endpoint", "requests": "Peticiones", "errors": "Errores",
                         "mean_latency_ms": "Latencia media (ms)", "p95_latency_ms": "p95 (ms)",
                         "mean_cost_usd": "Coste medio (USD)"}
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(f"Tokens en la ventana: {summary['tokens']['input']:,} de entrada, {summary['tokens']['output']:,} de salida.")

    st.divider()
    st.subheader("Calidad: último informe del conjunto de referencia")
    report = latest_eval_report()
    if report is None:
        st.info("No hay informes todavía. Se generan con `uv run python -m evals.run --http http://localhost:8000`.")
        return
    s = report["summary"]
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Acierto en rango", "—" if s["within_range_rate"] is None else f"{s['within_range_rate']:.0%}")
    q2.metric("Error medio", "—" if s["mean_absolute_error_eur"] is None else f"{s['mean_absolute_error_eur']:,.0f} EUR")
    q3.metric("Abstención correcta", {True: "Sí", False: "No", None: "—"}[s["abstention_correct"]])
    q4.metric("Casos que pasan", f"{s['cases_passing']}/{s['cases']}")
    st.caption(f"Generado {report['generated_at'][:19].replace('T', ' ')} UTC contra {report['target']}.")



# --- Barra lateral: observabilidad de la última llamada (estimación rápida) ---
with st.sidebar:
    st.header("🧠 Observabilidad")
    prompt_placeholder = st.empty()
    st.divider()
    st.subheader("Última llamada")
    metrics_placeholder = st.empty()

render_prompt_preview(
    prompt_placeholder,
    st.session_state.get("last_system_prompt"),
    st.session_state.get("last_metrics", {}).get("prompt_version"),
)
render_metrics(metrics_placeholder, st.session_state.get("last_metrics"))


tab_quick, tab_conversation, tab_grounded, tab_agent, tab_graph, tab_agents, tab_monitor = st.tabs(
    [
        "⚡ Estimación rápida",
        "💬 Conversación",
        "🔎 Estimación con fuentes",
        "🤖 Agente de estimación",
        "🕸️ Grafo de estimación",
        "👥 Agentes y revisión humana",
        "📊 Monitor",
    ]
)

# --- Pestaña 1: formulario tipado de un solo turno ---
with tab_quick:
    with st.form("estimation_form"):
        description = st.text_area(
            "Descripción del proyecto",
            placeholder="Describí el proyecto: qué necesita el cliente, alcance, plazos...",
            height=150,
        )
        col1, col2, col3 = st.columns(3)
        project_type = col1.selectbox("Tipo de proyecto", [t.value for t in ProjectType])
        detail_level = col2.selectbox(
            "Nivel de detalle", [d.value for d in DetailLevel], index=1
        )
        output_format = col3.selectbox("Formato de salida", [f.value for f in OutputFormat])
        prompt_version = st.selectbox(
            "Versión de prompt",
            PROMPT_VERSIONS,
            help="v1 y v2 comparten las mismas reglas de negocio; v2 tiene un tono más directo.",
        )

        with st.expander("➕ Proyectos de referencia (opcional)"):
            st.caption(
                "Proyectos pasados similares, para calibrar horas y alcance. "
                "Dejá el nombre vacío para omitir una fila."
            )
            reference_inputs = []
            for i in range(MAX_REFERENCE_PROJECTS):
                rcol1, rcol2, rcol3 = st.columns([2, 3, 1])
                name = rcol1.text_input("Nombre", key=f"ref_name_{i}")
                ref_description = rcol2.text_input("Descripción breve", key=f"ref_desc_{i}")
                hours = rcol3.number_input(
                    "Horas reales", min_value=0, step=1, key=f"ref_hours_{i}"
                )
                reference_inputs.append((name, ref_description, hours))

        submitted = st.form_submit_button("Generar estimación")

    if submitted:
        if len(description) < 20:
            st.error("La descripción debe tener al menos 20 caracteres.")
        else:
            reference_projects = [
                {"name": name, "description": ref_description, "hours": hours}
                for name, ref_description, hours in reference_inputs
                if name and ref_description and hours > 0
            ]

            payload = {
                "description": description,
                "project_type": project_type,
                "detail_level": detail_level,
                "output_format": output_format,
                "reference_projects": reference_projects or None,
            }

            # Render local del prompt, solo para mostrarlo en la sidebar. No
            # participa en la llamada real: esa la hace el servicio IA por HTTP,
            # renderizando el mismo template de nuevo del lado del servidor.
            system_preview, _ = render_estimation_prompt(
                EstimationRequest(**payload), version=prompt_version
            )

            st.subheader("Resultado")
            start_time = time.perf_counter()
            try:
                with st.spinner("Generando estimación..."):
                    result = call_estimate(payload, prompt_version)
            except RuntimeError as exc:
                st.error(str(exc))
                metrics_holder = {"error": str(exc)}
            else:
                st.markdown(format_estimation_markdown(result["result"]))
                metrics_holder = {
                    "model": result["model"],
                    "provider": result["provider"],
                    "prompt_version": result["prompt_version"],
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                    "elapsed_time": round(time.perf_counter() - start_time, 2),
                }

            st.session_state.last_metrics = metrics_holder
            st.session_state.last_system_prompt = system_preview

            # Actualizamos los placeholders de la sidebar in-place (sin rerun):
            # st.empty() permite reescribir su contenido más adelante en la
            # misma corrida del script.
            render_prompt_preview(
                prompt_placeholder, system_preview, metrics_holder.get("prompt_version")
            )
            render_metrics(metrics_placeholder, metrics_holder)


# --- Pestaña 2: conversación multi-turno con memoria ---
with tab_conversation:
    if "session_id" not in st.session_state:
        st.session_state.session_id = create_conversation_session()
        st.session_state.conversation_messages = []
        st.session_state.session_metadata = None
        st.session_state.session_history_turns = 0

    col_header, col_button = st.columns([4, 1])
    col_header.caption(f"Sesión: `{st.session_state.session_id}`")
    if col_button.button("🔄 Nueva conversación"):
        st.session_state.session_id = create_conversation_session()
        st.session_state.conversation_messages = []
        st.session_state.session_metadata = None
        st.session_state.session_history_turns = 0
        st.rerun()

    with st.expander("🧠 Memoria del proyecto (project_metadata)", expanded=True):
        metadata_placeholder = st.empty()
        render_project_metadata(
            metadata_placeholder,
            st.session_state.session_metadata,
            st.session_state.session_history_turns,
        )

    for message in st.session_state.conversation_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    uploaded_files = st.file_uploader(
        "Adjuntos (PDF o Word, opcional)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.session_id}",
    )

    if transcript := st.chat_input("Contá más sobre el proyecto..."):
        with st.chat_message("user"):
            st.markdown(transcript)
        st.session_state.conversation_messages.append({"role": "user", "content": transcript})

        start_time = time.perf_counter()
        with st.chat_message("assistant"):
            try:
                with st.spinner("Generando estimación..."):
                    response = call_session_estimate(
                        st.session_state.session_id, transcript, uploaded_files or []
                    )
            except RuntimeError as exc:
                st.error(str(exc))
                st.session_state.last_metrics = {"error": str(exc)}
            else:
                formatted = format_estimation_markdown(response["result"])
                st.markdown(formatted)
                st.session_state.conversation_messages.append(
                    {"role": "assistant", "content": formatted}
                )
                st.session_state.session_metadata = response.get("project_metadata")
                st.session_state.session_history_turns = response.get("history_turns")
                render_project_metadata(
                    metadata_placeholder,
                    st.session_state.session_metadata,
                    st.session_state.session_history_turns,
                )

                # La sidebar de "Observabilidad" es compartida entre las dos
                # pestañas: un turno de conversación también la actualiza, igual
                # que lo hace una estimación rápida.
                st.session_state.last_metrics = {
                    "model": response.get("model"),
                    "provider": response.get("provider"),
                    "prompt_version": response.get("prompt_version"),
                    "input_tokens": response.get("input_tokens"),
                    "output_tokens": response.get("output_tokens"),
                    "elapsed_time": round(time.perf_counter() - start_time, 2),
                }
        render_metrics(metrics_placeholder, st.session_state.last_metrics)


# --- Pestaña 3: estimación con fuentes verificables ---
with tab_grounded:
    st.caption(
        "Cada línea de la estimación cita el fragmento de presupuesto histórico del que "
        "se derivó, y el sistema verifica que esa fuente exista realmente entre los "
        "fragmentos recuperados. Los presupuestos históricos están en inglés: las "
        "consultas en inglés dan mejores resultados."
    )
    with st.form("grounded_form"):
        grounded_query = st.text_area(
            "Descripción del proyecto",
            placeholder="Ej.: Real-time payment gateway with fraud detection and settlement reconciliation",
            height=120,
            key="grounded_query",
        )
        gcol1, gcol2, gcol3 = st.columns(3)
        grounded_search_mode = gcol1.selectbox(
            "Tipo de búsqueda",
            list(SEARCH_MODE_LABELS),
            format_func=SEARCH_MODE_LABELS.get,
            key="grounded_search_mode",
        )
        grounded_k = gcol2.number_input(
            "Fragmentos a recuperar (k)", min_value=1, max_value=10, value=5, step=1,
            key="grounded_k",
        )
        grounded_rerank = gcol3.checkbox(
            "Reordenar con reranker (más lento)", key="grounded_rerank"
        )
        grounded_submitted = st.form_submit_button("Generar estimación con fuentes")

    if grounded_submitted:
        if len(grounded_query) < MIN_GROUNDED_QUERY_CHARS:
            st.session_state.grounded_outcome = {
                "error": f"La descripción debe tener al menos {MIN_GROUNDED_QUERY_CHARS} caracteres."
            }
        else:
            try:
                with st.spinner("Buscando fuentes y generando la estimación..."):
                    st.session_state.grounded_outcome = {
                        "body": call_grounded_estimate(
                            {
                                "query": grounded_query,
                                "k": int(grounded_k),
                                "search_mode": grounded_search_mode,
                                "rerank": grounded_rerank,
                            }
                        )
                    }
            except RuntimeError as exc:
                st.session_state.grounded_outcome = {"error": str(exc)}

    # Se guarda en session_state para que el resultado siga visible aunque otra
    # pestaña dispare un rerun.
    outcome = st.session_state.get("grounded_outcome")
    if outcome and "error" in outcome:
        st.error(outcome["error"])
    elif outcome:
        st.subheader("Resultado")
        render_grounded_result(outcome["body"])


# --- Tab 4: estimation agent (manual tool-calling loop) ---
with tab_agent:
    st.caption(
        "Pega la transcripción de una reunión. El agente decide por sí mismo cuántas "
        "búsquedas hacer: separa el proyecto en componentes, busca presupuestos históricos "
        "para cada uno, calcula y valida. Puede tardar uno o dos minutos. El archivo "
        "histórico es pequeño, así que algunos componentes pueden quedar sin referencia, "
        "y el total puede variar entre ejecuciones."
    )
    st.selectbox(
        "Cargar un ejemplo",
        list(AGENT_SAMPLES),
        key="agent_sample",
        on_change=load_agent_sample,
    )
    with st.form("agent_form"):
        agent_transcript = st.text_area(
            "Transcripción de la reunión",
            height=260,
            key="agent_transcript",
        )
        acol1, acol2 = st.columns(2)
        agent_model = acol1.selectbox(
            "Modelo",
            AGENT_MODELS,
            index=AGENT_MODELS.index(settings.agent_model) if settings.agent_model in AGENT_MODELS else 0,
            key="agent_model",
        )
        agent_effort = acol2.selectbox(
            "Esfuerzo de razonamiento",
            AGENT_EFFORTS,
            index=AGENT_EFFORTS.index(settings.agent_reasoning_effort),
            key="agent_effort",
        )
        agent_submitted = st.form_submit_button("Ejecutar el agente")

    if agent_submitted:
        if len(agent_transcript) < MIN_AGENT_TRANSCRIPT_CHARS:
            st.session_state.agent_outcome = {
                "error": f"La transcripción debe tener al menos {MIN_AGENT_TRANSCRIPT_CHARS} caracteres."
            }
        else:
            try:
                with st.spinner("El agente está trabajando (puede tardar uno o dos minutos)..."):
                    st.session_state.agent_outcome = {
                        "body": call_agent_estimate(
                            {
                                "transcript": agent_transcript,
                                "model": agent_model,
                                "effort": agent_effort,
                            }
                        )
                    }
            except RuntimeError as exc:
                st.session_state.agent_outcome = {"error": str(exc)}

    # Kept in session_state so the result stays visible even if another tab
    # triggers a rerun.
    agent_outcome = st.session_state.get("agent_outcome")
    if agent_outcome and "error" in agent_outcome:
        st.error(agent_outcome["error"])
    elif agent_outcome:
        st.subheader("Resultado")
        render_agent_result(agent_outcome["body"])


# --- Tab 5: estimation graph (LangGraph, checkpointed in Postgres) ---
with tab_graph:
    st.caption(
        "Pega la transcripción de una reunión. El flujo corre como un grafo de cinco pasos "
        "(requisitos, componentes, búsqueda, estimación y validación) y cada paso queda "
        "guardado en Postgres. La estimación termina como validada o a revisión según la "
        "validación. Puede tardar un minuto o más, y el total puede variar entre ejecuciones."
    )
    st.markdown("**El grafo**")
    st.graphviz_chart(graph_diagram(None), width="stretch")
    st.selectbox(
        "Cargar un ejemplo",
        list(GRAPH_SAMPLES),
        key="graph_sample",
        on_change=load_graph_sample,
    )
    with st.form("graph_form"):
        graph_transcript = st.text_area(
            "Transcripción de la reunión",
            height=260,
            key="graph_transcript",
        )
        graph_submitted = st.form_submit_button("Ejecutar el grafo")

    if graph_submitted:
        if len(graph_transcript) < MIN_AGENT_TRANSCRIPT_CHARS:
            st.session_state.graph_outcome = {
                "error": f"La transcripción debe tener al menos {MIN_AGENT_TRANSCRIPT_CHARS} caracteres."
            }
        else:
            try:
                with st.spinner("El grafo está en ejecución (puede tardar un minuto o más)..."):
                    body = call_graph_estimate({"transcript": graph_transcript})
                st.session_state.graph_outcome = {"body": body}
                # The id of the run just finished is offered to the lookup below.
                st.session_state.graph_lookup_id = body["estimation_id"]
                st.session_state.pop("graph_state_outcome", None)
            except RuntimeError as exc:
                st.session_state.graph_outcome = {"error": str(exc)}

    # Kept in session_state so the result stays visible even if another tab
    # triggers a rerun.
    graph_outcome = st.session_state.get("graph_outcome")
    if graph_outcome and "error" in graph_outcome:
        st.error(graph_outcome["error"])
    elif graph_outcome:
        st.subheader("Resultado")
        render_graph_result(graph_outcome["body"])

    st.divider()
    st.subheader("Estado guardado en Postgres")
    st.caption("Consulta lo que el checkpointer conservó de una ejecución, por su identificador.")
    with st.form("graph_lookup_form"):
        lookup_id = st.text_input("Identificador de la ejecución", key="graph_lookup_id")
        lookup_submitted = st.form_submit_button("Consultar estado guardado")
    if lookup_submitted:
        if not lookup_id.strip():
            st.session_state.graph_state_outcome = {"error": "Indica el identificador de una ejecución."}
        else:
            try:
                st.session_state.graph_state_outcome = {"state": fetch_graph_state(lookup_id)}
            except RuntimeError as exc:
                st.session_state.graph_state_outcome = {"error": str(exc)}
    state_outcome = st.session_state.get("graph_state_outcome")
    if state_outcome and "error" in state_outcome:
        st.error(state_outcome["error"])
    elif state_outcome:
        render_graph_state(state_outcome["state"])


# --- Tab 6: supervisor and specialist agents, with human review ---
with tab_agents:
    st.caption(
        "Un supervisor reparte el trabajo entre cuatro agentes especializados, cada uno con acceso "
        "solo a sus herramientas. Si la estimación no es fiable (confianza baja, componentes sin "
        "referencia o fuera de rango), la ejecución se pausa y espera la decisión de una persona; "
        "al enviarla, continúa desde el punto guardado en Postgres."
    )
    st.markdown("**Los agentes**")
    st.graphviz_chart(agents_diagram(None), width="stretch")
    st.selectbox(
        "Cargar un ejemplo",
        list(AGENTS_SAMPLES),
        key="agents_sample",
        on_change=load_agents_sample,
    )
    with st.form("agents_form"):
        agents_transcript = st.text_area("Transcripción de la reunión", height=260, key="agents_transcript")
        agents_submitted = st.form_submit_button("Ejecutar los agentes")

    if agents_submitted:
        if len(agents_transcript) < MIN_AGENT_TRANSCRIPT_CHARS:
            st.session_state.agents_outcome = {
                "error": f"La transcripción debe tener al menos {MIN_AGENT_TRANSCRIPT_CHARS} caracteres."
            }
        else:
            try:
                with st.spinner("Los agentes están trabajando (puede tardar un minuto o más)..."):
                    body = call_agents_estimate({"transcript": agents_transcript})
                st.session_state.agents_outcome = {"body": body}
                st.session_state.agents_lookup_id = body["estimation_id"]
            except RuntimeError as exc:
                st.session_state.agents_outcome = {"error": str(exc)}

    # Kept in session_state so the result stays visible if another tab reruns the page.
    agents_outcome = st.session_state.get("agents_outcome")
    if agents_outcome and "error" in agents_outcome:
        st.error(agents_outcome["error"])
    elif agents_outcome:
        agents_body = agents_outcome["body"]
        st.subheader("Resultado")
        render_agents_result(agents_body)

        if agents_body["status"] == "awaiting_human_review":
            st.subheader("Revisión humana")
            st.caption(
                "Aprueba la estimación tal como está, corrige las horas de los componentes o recházala. "
                "Solo se envían como ajuste las horas que cambies."
            )
            run_id = agents_body["estimation_id"]
            original = agents_body["pending_review"]["estimate"]["components"]
            with st.form("agents_review_form"):
                review_action = st.radio("Decisión", list(AGENTS_DECISIONS), horizontal=True, key=f"agents_action_{run_id}")
                review_hours = {
                    component["name"]: st.number_input(
                        f"{component['name']} (h)",
                        min_value=0.0,
                        value=float(component["hours"]),
                        step=10.0,
                        key=f"agents_hours_{run_id}_{index}",
                    )
                    for index, component in enumerate(original)
                }
                review_note = st.text_input("Nota del revisor", key=f"agents_note_{run_id}")
                review_submitted = st.form_submit_button("Enviar decisión y reanudar")
            if review_submitted:
                try:
                    with st.spinner("Reanudando desde el punto guardado..."):
                        resumed = call_agents_resume(
                            run_id, build_review_decision(review_action, original, review_hours, review_note)
                        )
                    st.session_state.agents_outcome = {"body": resumed}
                    st.rerun()
                except RuntimeError as exc:
                    st.error(str(exc))

    st.divider()
    st.subheader("Recuperar una ejecución")
    st.caption("Carga una ejecución por su identificador, por ejemplo una que quedó en pausa.")
    with st.form("agents_lookup_form"):
        agents_lookup_id = st.text_input("Identificador de la ejecución", key="agents_lookup_id")
        agents_lookup_submitted = st.form_submit_button("Cargar ejecución")
    if agents_lookup_submitted:
        if not agents_lookup_id.strip():
            st.session_state.agents_outcome = {"error": "Indica el identificador de una ejecución."}
        else:
            try:
                st.session_state.agents_outcome = {"body": fetch_agents_run(agents_lookup_id)}
            except RuntimeError as exc:
                st.session_state.agents_outcome = {"error": str(exc)}
        st.rerun()

# --- Pestaña 7: monitorización ---
with tab_monitor:
    render_monitor()
