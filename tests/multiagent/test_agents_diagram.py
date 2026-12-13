from langgraph.checkpoint.memory import InMemorySaver

from app.multiagent.build import build_agent_graph
from app.multiagent.diagram import agents_diagram
from tests.multiagent.fakes import make_agent_deps


def test_the_gate_is_coloured_by_how_the_run_ended():
    assert 'fillcolor="#F6DDA3"' in agents_diagram("awaiting_human_review")
    assert "(en pausa)" in agents_diagram("awaiting_human_review")
    assert "(aprobada)" in agents_diagram("validated")
    assert "(rechazada)" in agents_diagram("rejected")
    assert "(en pausa)" not in agents_diagram(None)


def test_diagram_draws_exactly_the_nodes_of_the_compiled_graph():
    deps, _ = make_agent_deps()
    real = set(build_agent_graph(InMemorySaver(), deps).get_graph().nodes) - {"__start__", "__end__"}
    ignored = {"digraph", "rankdir=LR;", "node", "edge", "START", "END", "}"}
    drawn = {
        line.split()[0]
        for line in agents_diagram(None).splitlines()
        if "[label=" in line and "->" not in line.split("[")[0] and line.split()[0] not in ignored
    }
    assert drawn == real
