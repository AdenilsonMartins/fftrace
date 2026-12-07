"""OpenTelemetry export: one span per step.

Attribute names follow the OpenTelemetry GenAI semantic conventions where they exist.
fftrace.* attributes carry what the conventions do not cover (cost, IR step index, status).
Spans have no parent-child links in V1. A span without a timestamp is laid out after the
previous span; such spans have no wall-clock meaning.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from fftrace import __version__
from fftrace.ir import Step, Trace

NS_PER_MS = 1_000_000


def build_spans(trace: Trace) -> list[ReadableSpan]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("fftrace", __version__)

    cursor = _to_ns(trace.session.started_at) or 0
    for step in trace.steps:
        start = _to_ns(step.timestamp) if step.timestamp else cursor
        end = start + int((step.latency_ms or 0.0) * NS_PER_MS)
        span = tracer.start_span(
            _span_name(trace, step), start_time=start, attributes=_attributes(trace, step)
        )
        span.end(end_time=end)
        cursor = end
    return list(exporter.get_finished_spans())


def export_otel(trace: Trace, path: Path) -> int:
    """Write the spans as a JSON array (OpenTelemetry SDK span format). Returns the span count."""
    payload = [json.loads(span.to_json(indent=None)) for span in build_spans(trace)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return len(payload)


def _to_ns(value: datetime | None) -> int | None:
    if value is None:
        return None
    return int(value.timestamp() * 1_000_000_000)


def _span_name(trace: Trace, step: Step) -> str:
    if step.type in ("tool_call", "tool_result"):
        return f"execute_tool {step.tool_name}" if step.tool_name else "execute_tool"
    model = trace.session.model
    return f"chat {model}" if model != "unknown" else "chat"


def _attributes(trace: Trace, step: Step) -> dict[str, str | int | float | bool]:
    tokens = step.tokens
    is_tool = step.type in ("tool_call", "tool_result")
    attrs: dict[str, str | int | float | bool] = {
        "gen_ai.system": trace.session.provider,
        "gen_ai.operation.name": "execute_tool" if is_tool else "chat",
        # input_tokens is the total prompt side (uncached + cache read + cache write).
        "gen_ai.usage.input_tokens": tokens.input + tokens.cached + tokens.cache_write,
        # output_tokens is the total completion side (visible output + reasoning).
        "gen_ai.usage.output_tokens": tokens.output + tokens.reasoning,
        "gen_ai.usage.cache_read.input_tokens": tokens.cached,
        "gen_ai.usage.cache_creation.input_tokens": tokens.cache_write,
        "gen_ai.usage.reasoning.output_tokens": tokens.reasoning,
        "fftrace.ir_version": trace.ir_version,
        "fftrace.session.id": trace.session.session_id,
        "fftrace.step.index": step.step_index,
        "fftrace.step.type": step.type,
        "fftrace.tool.status": step.tool_status,
    }
    if trace.session.model != "unknown":
        attrs["gen_ai.request.model"] = trace.session.model
    if step.tool_name:
        attrs["gen_ai.tool.name"] = step.tool_name
    if step.tool_call_id:
        attrs["gen_ai.tool.call.id"] = step.tool_call_id
    if step.cost_usd is not None:
        attrs["fftrace.cost_usd"] = step.cost_usd
    if step.latency_ms is not None:
        attrs["fftrace.latency_ms"] = step.latency_ms
    return attrs
