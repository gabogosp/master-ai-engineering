from app.graph.diagram import graph_diagram


def test_graph_diagram_highlights_the_final_node_that_was_reached():
    assert 'mark_needs_review [label="a revisión", fillcolor="#F6DDA3"' in graph_diagram("needs_review")
    assert 'mark_validated [label="validada", fillcolor="#EFEFEF"' in graph_diagram("needs_review")
    assert 'mark_validated [label="validada", fillcolor="#BFE5C8"' in graph_diagram("validated")
    # Before any run neither end is dimmed.
    assert "#9a9a9a" not in graph_diagram(None)


def test_diagram_draws_exactly_the_nodes_of_the_compiled_graph():
    from langgraph.checkpoint.memory import InMemorySaver

    from app.graph.build import build_graph
    from tests.graph.fakes import make_deps

    deps, _ = make_deps({}, {})
    real = set(build_graph(InMemorySaver(), deps).get_graph().nodes) - {"__start__", "__end__"}
    drawn = {
        line.split()[0]
        for line in graph_diagram(None).splitlines()
        if line.strip() and line.split()[0] not in {"digraph", "rankdir=LR;", "node", "edge", "START", "END", "}"}
        and "->" not in line and "[label=" in line
    }
    assert drawn == real
