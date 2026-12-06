"""Runs the estimation graph on a transcript file and writes a local trace.

    PYTHONPATH=. uv run python scripts/run_graph.py evals/agent/transcripts/complex.txt \
        --out evals/graph/trace_complex.txt

Uses the real retrieval and the Postgres checkpointer (database up, corpus
ingested) and the OpenAI API (OPENAI_API_KEY required). Spans are recorded
in-process and rendered as a tree; nothing is sent to Logfire without a token.
"""

import argparse
import asyncio
import json
from pathlib import Path
from uuid import uuid4

import logfire

from app.config import settings
from app.graph.observability import SpanTreeRecorder, configure_observability
from app.graph.runtime import runtime

LINE = "=" * 78


def summarize_update(node: str, update: dict) -> str:
    """One compact line per node, enough to follow what each step produced."""
    if node == "extract_requirements":
        return f"{len(update['requirements'])} requirements"
    if node == "classify_components":
        names = ", ".join(f"{c['name']} [{c['category']}]" for c in update["components"])
        return f"{len(update['components'])} components: {names}"
    if node == "search_budgets":
        per_component: dict[str, int] = {}
        for match in update["budget_matches"]:
            per_component[match["component"]] = per_component.get(match["component"], 0) + 1
        detail = ", ".join(f"{name}={count}" for name, count in per_component.items()) or "none"
        return f"{len(update['budget_matches'])} candidate references ({detail})"
    if node == "generate_estimate":
        est = update["estimate"]
        return f"total={est['total_hours']} h, unbudgeted={est['unbudgeted_components'] or 'none'}"
    if node == "validate_and_consolidate":
        return update["validation"]["summary"]
    return json.dumps(update, ensure_ascii=False)


async def run(transcript_path: Path, out: Path | None) -> str:
    transcript = transcript_path.read_text(encoding="utf-8")
    recorder = SpanTreeRecorder()
    configure_observability(recorder=recorder)
    graph = await runtime.graph()

    estimation_id = str(uuid4())
    config = {"configurable": {"thread_id": estimation_id}}
    node_lines: list[str] = []
    final: dict = {}
    try:
        with logfire.span("estimation run {estimation_id}", estimation_id=estimation_id):
            async for update in graph.astream({"transcript": transcript}, config, stream_mode="updates"):
                for node, delta in update.items():
                    line = f"[{node}] {summarize_update(node, delta)}"
                    print(line, flush=True)
                    node_lines.append(line)
        snapshot = await graph.aget_state(config)
        final = dict(snapshot.values)
        checkpoints = [s async for s in graph.aget_state_history(config)]
    finally:
        await runtime.close()

    estimate = final["estimate"]
    lines = [
        LINE,
        f"GRAPH RUN  transcript={transcript_path.name}  model={settings.graph_model}  effort={settings.graph_reasoning_effort}",
        f"estimation_id (thread_id)={estimation_id}",
        LINE,
        "NODE UPDATES",
        *node_lines,
        "",
        LINE,
        "SPAN TREE (Logfire, local)",
        LINE,
        recorder.render(),
        "",
        LINE,
        "FINAL ESTIMATE",
        LINE,
    ]
    for component in estimate["components"]:
        refs = ", ".join(component["reference_budget_ids"]) or "none"
        flag = "" if component["has_references"] else "  [NO REFERENCES]"
        lines.append(f"- {component['name']} ({component['category']}): {component['hours']} h  (references: {refs}){flag}")
        lines.append(f"    {component['rationale']}")
    lines += [
        f"TOTAL: {estimate['total_hours']} h",
        f"STATUS: {final['status']}",
        f"VALIDATION: {final['validation']['summary']}",
        f"ERRORS: {final.get('errors') or 'none'}",
        f"ASSUMPTIONS: {estimate['assumptions'] or 'none'}",
        f"CHECKPOINTS PERSISTED IN POSTGRES: {len(checkpoints)} (thread_id={estimation_id})",
    ]
    report = "\n".join(lines)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the estimation graph on a transcript file.")
    parser.add_argument("transcript", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="Write the full report to this file.")
    args = parser.parse_args()
    print(asyncio.run(run(args.transcript, args.out)))


if __name__ == "__main__":
    main()
