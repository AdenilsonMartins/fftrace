"""Anthropic Messages-style JSONL -> canonical IR.

Accepted input: one JSON object per line with "type": "message", "role", "content" (a list of
blocks: text, thinking, redacted_thinking, tool_use, tool_result), optional "usage", "model",
"timestamp" (ISO 8601), "session_id", and "latency_ms".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fftrace.ingest_common import (
    StepLog,
    attach_to_first,
    build_trace,
    count_or_zero,
    iter_records,
    optional_str,
    parse_timestamp,
    parse_tool_arguments,
    status_from_flag,
    to_latency,
)
from fftrace.ir import Tokens, Trace

PROVIDER = "anthropic"
REASONING_BLOCKS = frozenset({"thinking", "redacted_thinking"})


def parse_anthropic(path: Path) -> Trace:
    """Parse one Anthropic JSONL trace. Bad lines are skipped and reported as warnings."""
    warnings: list[str] = []
    log = StepLog()
    model: str | None = None
    session_id: str | None = None

    for line_no, record in iter_records(path, warnings):
        where = f"{path}:{line_no}"
        if record.get("type") != "message":
            warnings.append(f"{where}: unsupported record type {record.get('type')!r}, skipped")
            continue
        model = model or optional_str(record.get("model"))
        session_id = session_id or optional_str(record.get("session_id"))

        content: Any = record.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            warnings.append(f"{where}: message content is missing or not a list, skipped")
            continue

        role = optional_str(record.get("role")) or "unknown"
        ts = parse_timestamp(record.get("timestamp"))
        first_new = len(log.steps)
        for block in content:
            if isinstance(block, dict):
                _add_block(log, block, line_no, role, ts, where, warnings)
            else:
                warnings.append(f"{where}: non-object content block skipped")

        tokens = _anthropic_tokens(record.get("usage"), where, warnings)
        latency = to_latency(record.get("latency_ms"))
        attach_to_first(log, first_new, tokens, latency, where, warnings)

    return build_trace(
        path=path, provider=PROVIDER, log=log, warnings=warnings,
        model=model, session_id=session_id,
    )


def _add_block(
    log: StepLog,
    block: dict[str, Any],
    line: int,
    role: str,
    ts: Any,
    where: str,
    warnings: list[str],
) -> None:
    kind = block.get("type")
    if kind == "text":
        text = block.get("text")
        step = log.add(
            line=line, step_type="text", role=role,
            content=text if isinstance(text, str) else "", timestamp=ts,
        )
    elif kind in REASONING_BLOCKS:
        # Signed reasoning is opaque: stored verbatim, never re-interpreted.
        step = log.add(line=line, step_type="reasoning", role=role, content=block, timestamp=ts)
    elif kind == "tool_use":
        step = log.add(
            line=line, step_type="tool_call", role=role,
            tool_name=optional_str(block.get("name")) or "unknown",
            tool_call_id=optional_str(block.get("id")),
            tool_arguments=parse_tool_arguments(block.get("input"), where, warnings),
            timestamp=ts,
        )
    elif kind == "tool_result":
        step = log.add(
            line=line, step_type="tool_result", role=role,
            tool_call_id=optional_str(block.get("tool_use_id")),
            tool_status=status_from_flag(block.get("is_error")),  # type: ignore[arg-type]
            content=block.get("content"), timestamp=ts,
        )
    else:
        warnings.append(f"{where}: unsupported content block type {kind!r}, block skipped")
        return
    step.cache_control = "cache_control" in block


def _anthropic_tokens(usage: Any, where: str, warnings: list[str]) -> Tokens:
    """Anthropic input_tokens exclude cache reads and writes. Thinking is inside output_tokens."""
    if not isinstance(usage, dict):
        return Tokens()
    return Tokens(
        input=count_or_zero(usage, "input_tokens", where, warnings),
        output=count_or_zero(usage, "output_tokens", where, warnings),
        cached=count_or_zero(usage, "cache_read_input_tokens", where, warnings),
        cache_write=count_or_zero(usage, "cache_creation_input_tokens", where, warnings),
    )
