"""Helpers shared by the provider ingesters.

Ingesters never fail on a bad data line: they record a warning with file:line and continue.
Only a missing file or a file with no usable records is a fatal FfTraceError.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fftrace.ir import Session, Step, StepType, Tokens, Trace


class FfTraceError(Exception):
    """User-facing error. The message names the file and, when known, the line."""


def iter_records(path: Path, warnings: list[str]) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (line_number, record) for each valid JSON object line."""
    if not path.is_file():
        raise FfTraceError(f"{path}: file not found")
    with path.open("rb") as handle:
        for line_no, raw in enumerate(handle, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                record = json.loads(text.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                warnings.append(f"{path}:{line_no}: malformed line skipped ({exc})")
                continue
            if not isinstance(record, dict):
                warnings.append(f"{path}:{line_no}: expected a JSON object, line skipped")
                continue
            yield line_no, record


class StepLog:
    """Collects steps in file order. step_index is assigned here, so it is always contiguous."""

    def __init__(self) -> None:
        self.steps: list[Step] = []

    def add(self, *, line: int, step_type: StepType, **fields: Any) -> Step:
        step = Step(step_index=len(self.steps), source_line=line, type=step_type, **fields)
        self.steps.append(step)
        return step


def parse_timestamp(value: Any) -> datetime | None:
    """Accept ISO 8601 strings or Unix seconds. Naive times are read as UTC."""
    if isinstance(value, bool):
        return None
    try:
        if isinstance(value, (int, float)):
            parsed = datetime.fromtimestamp(value, tz=UTC)
        elif isinstance(value, str):
            parsed = datetime.fromisoformat(value)
        else:
            return None
    except (ValueError, OverflowError, OSError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def to_latency(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    return float(value)


def count_or_zero(source: dict[str, Any], key: str, where: str, warnings: list[str]) -> int:
    """Missing token counts become 0. Present but invalid counts are reported and become 0."""
    value = source.get(key)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        warnings.append(f"{where}: {key} is not a non-negative integer, treated as 0")
        return 0
    return value


def status_from_flag(flag: Any) -> str:
    if flag is True:
        return "error"
    if flag is False:
        return "ok"
    return "unknown"


def parse_tool_arguments(raw: Any, where: str, warnings: list[str]) -> dict[str, Any]:
    """Normalize tool arguments (object, JSON string, or missing) into a dict.

    Unparseable arguments are kept as {"_raw": <original>} so nothing is lost.
    """
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            warnings.append(f"{where}: tool arguments are not valid JSON, kept as raw text")
            return {"_raw": raw}
        if isinstance(parsed, dict):
            return parsed
        warnings.append(f"{where}: tool arguments are not a JSON object, kept as raw text")
        return {"_raw": raw}
    warnings.append(f"{where}: unsupported tool argument type, kept as raw value")
    return {"_raw": raw}


def attach_to_first(
    log: StepLog,
    first_index: int,
    tokens: Tokens,
    latency: float | None,
    where: str,
    warnings: list[str],
) -> None:
    """Attach a message-level usage and latency to the first step it produced.

    Usage is attached once per message, so totals never double count.
    """
    if len(log.steps) <= first_index:
        if tokens.total:
            warnings.append(f"{where}: usage present but no usable content; tokens not attributed")
        return
    first = log.steps[first_index]
    if tokens.total:
        first.tokens = tokens
    if latency is not None:
        first.latency_ms = latency


def build_trace(
    *,
    path: Path,
    provider: str,
    log: StepLog,
    warnings: list[str],
    model: str | None,
    session_id: str | None,
) -> Trace:
    if not log.steps:
        raise FfTraceError(
            f"{path}: no usable {provider} records found "
            "(empty file, or another format; try --provider)"
        )
    stamps = [s.timestamp for s in log.steps if s.timestamp is not None]
    session = Session(
        session_id=session_id or path.stem,
        provider=provider,  # type: ignore[arg-type]
        model=model or "unknown",
        started_at=min(stamps) if stamps else None,
        ended_at=max(stamps) if stamps else None,
    )
    return Trace(session=session, steps=log.steps, warnings=warnings)
