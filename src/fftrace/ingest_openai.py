"""OpenAI chat-completions-style JSONL -> canonical IR.

Accepted input, one JSON object per line:
- completion records: {"model", "created" (Unix seconds), "choices": [{"message": {...}}],
  "usage": {...}, "latency_ms"}; a message may hold "content" and "tool_calls".
- tool results: {"role": "tool", "tool_call_id", "content", "is_error" (optional), "created"}
- plain messages: {"role": "user" | "system" | "developer" | "assistant", "content": "..."}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fftrace.ingest_common import (
    StepLog,
    as_dict,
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

PROVIDER = "openai"
TEXT_ROLES = frozenset({"user", "system", "developer", "assistant"})


def parse_openai(path: Path) -> Trace:
    """Parse one OpenAI JSONL trace. Bad lines are skipped and reported as warnings."""
    warnings: list[str] = []
    log = StepLog()
    model: str | None = None
    session_id: str | None = None

    for line_no, record in iter_records(path, warnings):
        where = f"{path}:{line_no}"
        model = model or optional_str(record.get("model"))
        session_id = session_id or optional_str(record.get("session_id"))
        ts = parse_timestamp(record.get("timestamp", record.get("created")))

        if isinstance(record.get("choices"), list):
            _parse_completion(log, record, line_no, ts, where, warnings)
        elif record.get("role") == "tool":
            _parse_tool_message(log, record, line_no, ts)
        elif record.get("role") in TEXT_ROLES:
            _parse_text_message(log, record, line_no, ts, where, warnings)
        else:
            warnings.append(f"{where}: unsupported OpenAI record, skipped")

    return build_trace(
        path=path, provider=PROVIDER, log=log, warnings=warnings,
        model=model, session_id=session_id,
    )


def _parse_completion(
    log: StepLog, record: dict[str, Any], line_no: int, ts: Any, where: str, warnings: list[str]
) -> None:
    first_new = len(log.steps)
    for choice in record["choices"]:
        message = as_dict(choice).get("message")
        if not isinstance(message, dict):
            warnings.append(f"{where}: choice without a message object, skipped")
            continue
        role = optional_str(message.get("role")) or "assistant"
        text = message.get("content")
        if isinstance(text, str) and text:
            log.add(line=line_no, step_type="text", role=role, content=text, timestamp=ts)
        tool_calls = message.get("tool_calls")
        for call in tool_calls if isinstance(tool_calls, list) else []:
            _add_tool_call(log, call, line_no, ts, where, warnings)

    tokens = _openai_tokens(record.get("usage"), where, warnings)
    latency = to_latency(record.get("latency_ms"))
    attach_to_first(log, first_new, tokens, latency, where, warnings)


def _add_tool_call(
    log: StepLog, call: Any, line_no: int, ts: Any, where: str, warnings: list[str]
) -> None:
    if not isinstance(call, dict):
        warnings.append(f"{where}: tool call entry is not an object, skipped")
        return
    function = as_dict(call.get("function"))
    log.add(
        line=line_no, step_type="tool_call", role="assistant",
        tool_name=optional_str(function.get("name")) or "unknown",
        tool_call_id=optional_str(call.get("id")),
        tool_arguments=parse_tool_arguments(function.get("arguments"), where, warnings),
        timestamp=ts,
    )


def _parse_tool_message(log: StepLog, record: dict[str, Any], line_no: int, ts: Any) -> None:
    # OpenAI has no error flag on tool messages: status is "unknown" unless the line says so.
    status = status_from_flag(record.get("is_error"))
    if status == "unknown":
        if record.get("status") in ("ok", "error"):
            status = record["status"]
        elif record.get("error"):
            status = "error"
    log.add(
        line=line_no, step_type="tool_result", role="tool",
        tool_call_id=optional_str(record.get("tool_call_id")),
        tool_status=status,  # type: ignore[arg-type]
        content=record.get("content"), timestamp=ts,
    )


def _parse_text_message(
    log: StepLog, record: dict[str, Any], line_no: int, ts: Any, where: str, warnings: list[str]
) -> None:
    content = record.get("content")
    if not isinstance(content, str):
        warnings.append(f"{where}: message content is not text, skipped")
        return
    log.add(
        line=line_no, step_type="text",
        role=optional_str(record.get("role")) or "unknown",
        content=content, timestamp=ts,
    )


def _openai_tokens(usage: Any, where: str, warnings: list[str]) -> Tokens:
    """prompt_tokens include cached tokens; completion_tokens include reasoning tokens.

    The IR splits them so that no token is counted twice.
    """
    if not isinstance(usage, dict):
        return Tokens()
    prompt = count_or_zero(usage, "prompt_tokens", where, warnings)
    completion = count_or_zero(usage, "completion_tokens", where, warnings)
    cached = count_or_zero(as_dict(usage.get("prompt_tokens_details")), "cached_tokens", where, warnings)
    reasoning = count_or_zero(
        as_dict(usage.get("completion_tokens_details")), "reasoning_tokens", where, warnings
    )
    if cached > prompt or reasoning > completion:
        warnings.append(f"{where}: detail token count exceeds its total, clamped")
    cached = min(cached, prompt)
    reasoning = min(reasoning, completion)
    return Tokens(
        input=prompt - cached,
        output=completion - reasoning,
        cached=cached,
        reasoning=reasoning,
    )
