"""Graphviz source of the multi-agent graph, for display."""

AGENT_NODES = [
    ("requirements_extractor", "requirements_extractor\\n(sin tools)"),
    ("budget_searcher", "budget_searcher\\nsearch_budgets"),
    ("estimate_generator", "estimate_generator\\ncalculate_estimate"),
    ("coherence_validator", "coherence_validator\\nvalidate_estimate"),
]

_PAUSED = "#F6DDA3"
_DONE = "#BFE5C8"
_REJECTED = "#F0B8B8"


def agents_diagram(status: str | None) -> str:
    """Graphviz source of the supervisor and its specialists. The review gate is
    coloured according to how the run ended (paused, completed or rejected)."""
    gate_fill, gate_label = {
        "awaiting_human_review": (_PAUSED, "revisión humana\\n(en pausa)"),
        "validated": (_DONE, "revisión humana\\n(aprobada)"),
        "needs_review": (_PAUSED, "revisión humana\\n(no requerida)"),
        "rejected": (_REJECTED, "revisión humana\\n(rechazada)"),
    }.get(status or "", ("#E3EAF5", "revisión humana"))
    lines = [
        "digraph G {",
        '  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.5;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
        'fillcolor="#E3EAF5", fontcolor="#1a1a1a", color="#7a8aa6"];',
        '  edge [color="#7a8aa6", fontname="Helvetica", fontsize=10, fontcolor="#7a8aa6"];',
        '  START [shape=circle, label="", width=0.2, fillcolor="#7a8aa6"];',
        '  END [shape=doublecircle, label="", width=0.2, fillcolor="#7a8aa6"];',
        '  supervisor [label="supervisor\\n(decide el siguiente)", fillcolor="#D5CCF0"];',
    ]
    for name, label in AGENT_NODES:
        lines.append(f'  {name} [label="{label}"];')
        lines.append(f"  supervisor -> {name}; {name} -> supervisor [style=dashed];")
    lines.append(f'  human_review_gate [label="{gate_label}", fillcolor="{gate_fill}"];')
    lines.append("  START -> supervisor;")
    lines.append('  supervisor -> human_review_gate [label="finish"];')
    lines.append("  human_review_gate -> END;")
    lines.append("}")
    return "\n".join(lines)
