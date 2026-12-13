import logfire
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.build import build_graph
from app.graph.observability import SpanTreeRecorder, configure_observability
from app.prompts.loader import render_graph_prompt
from tests.graph.fakes import CORE_CHUNKS, default_outputs, make_deps

TRANSCRIPT = "A discovery meeting transcript, long enough to be a realistic input for the graph."


async def test_a_run_produces_one_span_per_node_nested_under_the_run_span():
    recorder = SpanTreeRecorder()
    configure_observability(recorder=recorder)
    deps, _ = make_deps(default_outputs(), {"orders api": CORE_CHUNKS})
    graph = build_graph(InMemorySaver(), deps)
    with logfire.span("estimation run {estimation_id}", estimation_id="x"):
        await graph.ainvoke({"transcript": TRANSCRIPT}, {"configurable": {"thread_id": "obs"}})

    names = [s.name for s in recorder.spans]
    for node in (
        "extract_requirements",
        "classify_components",
        "search_budgets",
        "generate_estimate",
        "validate_and_consolidate",
    ):
        assert names.count(f"node: {node}") == 1
    # One child span per component searched, inside the search node.
    assert sum(1 for n in names if n.startswith("search component")) == 2

    tree = recorder.render()
    assert "estimation run x" in tree
    assert "  node: extract_requirements" in tree
    assert "components_count=2" in tree
    # Instrumentation noise is not printed.
    assert "logfire." not in tree


def test_empty_recorder_renders_a_placeholder():
    assert SpanTreeRecorder().render() == "(no spans recorded)"


def test_prompts_are_structured_in_sections():
    for name in ("extract_requirements", "classify_components", "select_references"):
        prompt = render_graph_prompt(name, matches_per_component=4)
        for section in ("# Role", "# Objective", "# Method", "# Constraints", "# Output format"):
            assert section in prompt


def test_selector_prompt_requires_comparable_functions_not_just_domain():
    prompt = render_graph_prompt("select_references", matches_per_component=4)
    assert "same main functions" in prompt
    assert "up to 4 candidates" in prompt
    assert "Do not compute or propose hours" in prompt


def test_classifier_prompt_asks_for_english_function_queries():
    prompt = render_graph_prompt("classify_components")
    assert "Describe functions, not the client or the sector." in prompt


def test_component_names_that_mention_authentication_are_not_scrubbed():
    recorder = SpanTreeRecorder()
    configure_observability(recorder=recorder)
    with logfire.span("search component {name}", name="Authentication system") as span:
        span.set_attribute("rationale", "Implements authentication flows")
        span.set_attribute("password", "hunter2")
    tree = recorder.render()
    assert "search component Authentication system" in tree
    assert "Implements authentication flows" in tree
    # Other credential-like keys are still hidden.
    assert "hunter2" not in tree
