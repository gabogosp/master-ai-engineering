"""Runs the multi-agent estimation on a transcript and writes a local trace.

    PYTHONPATH=. uv run python scripts/run_multiagent.py \
        evals/multiagent/transcripts/orbita_edge_case.txt \
        --decision adjust --hours "QKD=700" \
        --note "QKD has no precedent; hours set from a spike on the vendor SDK" \
        --out evals/multiagent/trace_orbita_edge_case.txt

The run goes on until the estimate is done or the review gate pauses it. When it
pauses, the script resumes it from the Postgres checkpoint with the decision
given on the command line (approve, adjust or reject) and finishes the run.
Uses the real retrieval and the Postgres checkpointer (database up, corpus
ingested) and the OpenAI API. Spans are recorded in-process and rendered as a
tree; nothing is sent to Logfire without a token.
"""

import argparse
import asyncio
from pathlib import Path
from uuid import uuid4

import logfire
from langgraph.types import Command

from app.config import settings
from app.graph.observability import SpanTreeRecorder, configure_observability
from app.graph.runtime import runtime
from app.multiagent.runtime import agent_runtime, thread_config
from app.multiagent.schemas import ReviewDecision

LINE = "=" * 78


def parse_hours(items: list[str]) -> dict[str, float]:
    hours: dict[str, float] = {}
    for item in items:
        name, _, value = item.rpartition("=")
        if not name:
            raise SystemExit(f"--hours expects 'component=hours', got {item!r}")
        hours[name.strip()] = float(value)
    return hours


def resolve_names(hours: dict[str, float], estimate: dict) -> dict[str, float]:
    """Match each key to the one component whose name contains it (case-insensitive),
    so the command line does not need the exact, run-dependent component names."""
    names = [c["name"] for c in estimate["components"]]
    resolved: dict[str, float] = {}
    for fragment, value in hours.items():
        matches = [name for name in names if fragment.lower() in name.lower()]
        if not matches:
            print(f"-- note: --hours key {fragment!r} matches no component in this run; ignored", flush=True)
            continue
        if len(matches) > 1:
            raise SystemExit(f"--hours key {fragment!r} is ambiguous: {matches}")
        resolved[matches[0]] = value
    return resolved


def describe(node: str, delta: dict) -> str | None:
    """One line per supervisor decision or agent step."""
    if node == "supervisor":
        row = delta["routing_history"][0]
        return f"[supervisor] step {row['step']} -> {row['next_agent']} ({row['source']}): {row['reason']}"
    if node == "human_review_gate":
        return f"[human_review_gate] status={delta.get('status')}"
    rows = delta.get("agent_contributions") or []
    return f"[{node}] " + "; ".join(f"{r['action']}: {r['summary']}" for r in rows) if rows else f"[{node}]"


async def stream(graph, payload, config, lines: list[str], *, can_pause: bool = True) -> dict | None:
    """Print the updates as they arrive; returns the interrupt payload if the run paused.

    While resuming, the stream echoes the interrupt that has just been answered;
    `can_pause=False` ignores it (the state after the resume tells whether the run finished)."""
    pending = None
    async for update in graph.astream(payload, config, stream_mode="updates"):
        for node, delta in update.items():
            if node == "__interrupt__":
                if not can_pause:
                    continue
                pending = delta[0].value
                line = f"[PAUSED] human review required: {'; '.join(pending['reasons'])}"
            else:
                line = describe(node, delta)
            if line:
                print(line, flush=True)
                lines.append(line)
    return pending


async def run(transcript_path: Path, decision: ReviewDecision, out: Path | None) -> str:
    transcript = transcript_path.read_text(encoding="utf-8")
    recorder = SpanTreeRecorder()
    configure_observability(recorder=recorder)
    graph = await agent_runtime.graph()

    estimation_id = str(uuid4())
    config = thread_config(estimation_id)
    start_lines: list[str] = []
    resume_lines: list[str] = []
    review = None
    try:
        with logfire.span("multi-agent run {estimation_id}", estimation_id=estimation_id):
            review = await stream(
                graph, {"transcript": transcript, "estimation_id": estimation_id}, config, start_lines
            )
        paused_snapshot = await graph.aget_state(config)
        paused_next = list(paused_snapshot.next)
        if review is not None:
            decision = decision.model_copy(
                update={"component_hours": resolve_names(decision.component_hours, review["estimate"])}
            )
            print(f"-- paused; resuming from the checkpoint with decision={decision.decision} --", flush=True)
            with logfire.span("multi-agent resume {estimation_id}", estimation_id=estimation_id):
                await stream(graph, Command(resume=decision.model_dump()), config, resume_lines, can_pause=False)
        snapshot = await graph.aget_state(config)
        final_next = list(snapshot.next)
        final = dict(snapshot.values)
        checkpoints = [s async for s in graph.aget_state_history(config)]
    finally:
        await runtime.close()

    estimate = final["estimate"]
    lines = [
        LINE,
        f"MULTI-AGENT RUN  transcript={transcript_path.name}  model={settings.graph_model}  "
        f"router={settings.multiagent_router}:{settings.multiagent_router_model}",
        f"estimation_id={estimation_id}  thread_id={config['configurable']['thread_id']}",
        LINE,
        "PHASE 1: run until done or paused",
        *start_lines,
        f"graph.next after phase 1: {paused_next or 'none (finished)'}",
    ]
    if review is not None:
        lines += [
            "",
            "PENDING REVIEW (stored in the checkpoint)",
            *[f"  - {reason}" for reason in review["reasons"]],
            f"  confidence={review['confidence']}  threshold={review['threshold']}",
            "",
            f"PHASE 2: resume with decision={decision.decision}  note={decision.note!r}  hours={decision.component_hours or '-'}",
            *resume_lines,
            f"graph.next after phase 2: {final_next or 'none (finished)'}",
        ]
    lines += [
        "",
        LINE,
        "ROUTING DECISIONS",
        LINE,
        *[
            f"{row['step']}. supervisor -> {row['next_agent']:<24} [{row['source']}]  {row['reason']}"
            for row in final["routing_history"]
        ],
        "",
        LINE,
        "TOOL PRIVILEGES AND AUDIT TRAIL",
        LINE,
        *[
            f"[{row['outcome']:^6}] step {row['step']} {row['agent']:<24} {row['action']:<26} "
            f"{row['summary'][:70]}  ({row['args_digest'] or '-'}, {row['duration_ms'] if row['duration_ms'] is not None else '-'} ms)"
            for row in final["agent_contributions"]
        ],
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
        flags = ("" if component["has_references"] else "  [NO REFERENCES]") + (
            "  [ADJUSTED BY REVIEWER]" if component.get("adjusted_by_human") else ""
        )
        lines.append(f"- {component['name']} ({component['category']}): {component['hours']} h  (references: {refs}){flags}")
        lines.append(f"    {component['rationale']}")
    lines += [
        f"TOTAL: {estimate['total_hours']} h",
        f"STATUS: {final['status']}",
        f"CONFIDENCE: {final['confidence']}  (grounded components: {final['grounded_components']}/{len(final['components'])})",
        f"VALIDATION: {final['validation']['summary']}",
        f"HUMAN DECISION: {final.get('human_decision') or 'none'}",
        f"ERRORS: {final.get('errors') or 'none'}",
        f"CHECKPOINTS PERSISTED IN POSTGRES: {len(checkpoints)}",
    ]
    report = "\n".join(lines)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multi-agent estimation on a transcript file.")
    parser.add_argument("transcript", type=Path)
    parser.add_argument("--decision", choices=["approve", "adjust", "reject"], default="approve")
    parser.add_argument("--hours", action="append", default=[], help="name fragment=hours (for --decision adjust)")
    parser.add_argument("--note", default="")
    parser.add_argument("--out", type=Path, default=None, help="Write the full report to this file.")
    args = parser.parse_args()
    decision = ReviewDecision(decision=args.decision, component_hours=parse_hours(args.hours), note=args.note)
    print(asyncio.run(run(args.transcript, decision, args.out)))


if __name__ == "__main__":
    main()
