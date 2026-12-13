"""Logfire setup and a local span recorder.

Logfire exports spans to its cloud only when `LOGFIRE_TOKEN` is set; without a
token the process stays fully local. `SpanTreeRecorder` is an extra in-process
exporter that keeps the finished spans so a run can be rendered as an indented
tree with durations, which is how the traces under `evals/` were produced.
"""

from collections.abc import Sequence
from typing import Any

import logfire
from fastapi import FastAPI
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from app.config import settings

# Attributes added by the instrumentation that say nothing about the work done.
_HIDDEN_PREFIXES = ("logfire.", "code.", "thread.", "db.", "net.", "http.target", "http.host", "http.scheme", "http.method")
_MAX_VALUE_CHARS = 110


class SpanTreeRecorder(SpanExporter):
    def __init__(self) -> None:
        self._spans: list[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self._spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:  # pragma: no cover - nothing to release
        pass

    def clear(self) -> None:
        self._spans.clear()

    @property
    def spans(self) -> list[ReadableSpan]:
        return list(self._spans)

    def render(self) -> str:
        """Indented tree of the recorded spans: start offset, duration, name and
        the attributes set by our own code."""
        spans = sorted(self._spans, key=lambda s: s.start_time)
        if not spans:
            return "(no spans recorded)"
        ids = {s.context.span_id for s in spans}
        children: dict[int | None, list[ReadableSpan]] = {}
        for span in spans:
            parent = span.parent.span_id if span.parent else None
            children.setdefault(parent if parent in ids else None, []).append(span)
        origin = spans[0].start_time
        lines: list[str] = []

        def walk(span: ReadableSpan, depth: int) -> None:
            offset = (span.start_time - origin) / 1e9
            duration = (span.end_time - span.start_time) / 1e9
            lines.append(f"{offset:8.2f}s {duration:8.2f}s  {'  ' * depth}{_label(span)}{_format_attributes(span)}")
            for child in children.get(span.context.span_id, []):
                walk(child, depth + 1)

        for root in children.get(None, []):
            walk(root, 0)
        header = f"{'start':>9} {'duration':>9}  span"
        return "\n".join([header, *lines])


def _label(span: ReadableSpan) -> str:
    """Logfire keeps the name as a template ("search component {name}") and the
    formatted text in `logfire.msg`; the formatted text reads better."""
    return " ".join(str((span.attributes or {}).get("logfire.msg") or span.name).split())


def _format_attributes(span: ReadableSpan) -> str:
    items = []
    for key, value in (span.attributes or {}).items():
        if key.startswith(_HIDDEN_PREFIXES) or key == "name":
            continue
        text = str(value)
        if len(text) > _MAX_VALUE_CHARS:
            text = text[: _MAX_VALUE_CHARS - 3] + "..."
        items.append(f"{key}={text}")
    return f"  [{', '.join(items)}]" if items else ""


def _keep_auth_wording(match: logfire.ScrubMatch) -> Any:
    """Logfire hides any text containing "auth" as if it were a credential. Here
    the spans carry component names and rationales written by the flow itself
    ("Authentication system"), so that one pattern is allowed through; the others
    (password, secret, token, api key...) keep being scrubbed."""
    return match.value if match.pattern_match.group(0).lower() == "auth" else None


def configure_observability(
    app: FastAPI | None = None, *, recorder: SpanTreeRecorder | None = None
) -> None:
    """Configure Logfire and instrument the stack the graph runs on.

    `send_to_logfire="if-token-present"` keeps the process local when no token
    is configured. The httpx instrumentation captures the OpenAI Responses API
    calls (the SDK uses httpx); asyncpg and psycopg capture the retrieval
    queries and the checkpoint writes respectively.
    """
    extra: list[Any] = [SimpleSpanProcessor(recorder)] if recorder is not None else []
    logfire.configure(
        service_name=settings.logfire_service_name,
        send_to_logfire="if-token-present",
        console=None if settings.logfire_console else False,
        additional_span_processors=extra,
        scrubbing=logfire.ScrubbingOptions(callback=_keep_auth_wording),
    )
    if app is not None:
        logfire.instrument_fastapi(app)
    logfire.instrument_asyncpg()
    logfire.instrument_psycopg()
    logfire.instrument_httpx()
