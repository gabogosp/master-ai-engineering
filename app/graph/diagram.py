"""Graphviz source of the estimation graph, for display."""

GRAPH_NODES = [
    ("extract_requirements", "extraer\\nrequisitos"),
    ("classify_components", "clasificar\\ncomponentes"),
    ("search_budgets", "buscar\\npresupuestos"),
    ("generate_estimate", "generar\\nestimación"),
    ("validate_and_consolidate", "validar y\\nconsolidar"),
]


def graph_diagram(status: str | None) -> str:
    """Graphviz source of the estimation graph. When a run finished, the final
    node it ended in is highlighted and the other one is dimmed."""
    chosen = {"validated": "mark_validated", "needs_review": "mark_needs_review"}.get(status or "")
    colors = {"mark_validated": "#BFE5C8", "mark_needs_review": "#F6DDA3"}
    lines = [
        "digraph G {",
        '  rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.35;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
        'fillcolor="#E3EAF5", fontcolor="#1a1a1a", color="#7a8aa6"];',
        '  edge [color="#7a8aa6", fontname="Helvetica", fontsize=10, fontcolor="#7a8aa6"];',
        '  START [shape=circle, label="", width=0.2, fillcolor="#7a8aa6"];',
        '  END [shape=doublecircle, label="", width=0.2, fillcolor="#7a8aa6"];',
    ]
    for name, label in GRAPH_NODES:
        lines.append(f'  {name} [label="{label}"];')
    for name, label in (("mark_validated", "validada"), ("mark_needs_review", "a revisión")):
        fill = colors[name] if chosen == name else "#EFEFEF"
        font = "#1a1a1a" if chosen in (None, name) else "#9a9a9a"
        lines.append(f'  {name} [label="{label}", fillcolor="{fill}", fontcolor="{font}"];')
    chain = ["START"] + [name for name, _ in GRAPH_NODES]
    lines.append("  " + " -> ".join(chain) + ";")
    lines.append('  validate_and_consolidate -> mark_validated [label="sin issues"];')
    lines.append('  validate_and_consolidate -> mark_needs_review [label="con issues"];')
    lines.append("  mark_validated -> END; mark_needs_review -> END;")
    lines.append("}")
    return "\n".join(lines)
