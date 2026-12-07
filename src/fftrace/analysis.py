"""Offline analysis: tokens, cost, latency, tool calls and loop detection.

No network, no model call, no tool execution. Same input files always give the same output.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from fftrace.ir import Step, Tokens, Totals, Trace

LOOP_THRESHOLD = 3
PRICES_PATH = Path(__file__).with_name("prices.json")
_RATE_FIELDS = ("input", "output", "cached", "reasoning", "cache_write")


def load_prices(path: Path = PRICES_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def find_price(models: dict[str, dict[str, float]], model: str) -> dict[str, float] | None:
    """Exact match first, then the longest table key that prefixes the name (dated snapshots)."""
    if model in models:
        return models[model]
    candidates = [key for key in models if model.startswith(key)]
    if not candidates:
        return None
    return models[max(candidates, key=len)]


def compute_cost(tokens: Tokens, price: dict[str, float]) -> float | None:
    """USD = sum(count * rate_per_million) / 1e6. None if a used token class has no rate."""
    total = 0.0
    for field in _RATE_FIELDS:
        count = getattr(tokens, field)
        if count == 0:
            continue
        rate = price.get(f"price_{field}")
        if rate is None:
            return None
        total += count * rate
    return total / 1_000_000


def link_tool_results(steps: list[Step]) -> None:
    """Copy name, status and latency from each tool_result onto its tool_call (by tool_call_id)."""
    calls = {s.tool_call_id: s for s in steps if s.type == "tool_call" and s.tool_call_id}
    for result in steps:
        if result.type != "tool_result" or not result.tool_call_id:
            continue
        call = calls.get(result.tool_call_id)
        if call is None:
            continue
        result.tool_name = call.tool_name
        if result.tool_status != "unknown":
            call.tool_status = result.tool_status
        if call.latency_ms is None and call.timestamp and result.timestamp:
            delta_ms = (result.timestamp - call.timestamp).total_seconds() * 1000
            if delta_ms >= 0:
                call.latency_ms = delta_ms


def normalize_arguments(arguments: dict[str, Any] | None) -> str:
    """Canonical JSON: sorted keys, no spaces. Key order never makes two calls differ."""
    return json.dumps(arguments or {}, sort_keys=True, separators=(",", ":"), default=str)


def detect_loops(steps: list[Step]) -> tuple[bool, str | None, int]:
    """Flag the most repeated (tool_name, arguments) pair if it occurs LOOP_THRESHOLD+ times."""
    counts: Counter[tuple[str, str]] = Counter()
    for step in steps:
        if step.type == "tool_call":
            counts[(step.tool_name or "unknown", normalize_arguments(step.tool_arguments))] += 1
    if not counts:
        return False, None, 0
    (tool_name, _), count = counts.most_common(1)[0]
    if count < LOOP_THRESHOLD:
        return False, None, 0
    return True, tool_name, count


def build_totals(steps: list[Step]) -> Totals:
    costs = [s.cost_usd for s in steps]
    calls = [s for s in steps if s.type == "tool_call"]
    loop_suspected, loop_tool, loop_count = detect_loops(steps)
    return Totals(
        total_tokens=sum(s.tokens.total for s in steps),
        total_cost_usd=None if any(c is None for c in costs)
        else round(sum(c for c in costs if c is not None), 10),
        total_latency_ms=round(sum(s.latency_ms or 0.0 for s in steps), 3),
        tool_calls_total=len(calls),
        tool_calls_failed=sum(1 for c in calls if c.tool_status == "error"),
        loop_suspected=loop_suspected,
        loop_tool=loop_tool,
        loop_count=loop_count,
    )


def analyze(trace: Trace, prices: dict[str, Any] | None = None) -> Trace:
    """Fill per-step costs, link tool results, and compute totals. Run once per trace."""
    if prices is None:
        prices = load_prices()
    model = trace.session.model
    price = find_price(prices.get("models", {}), model)
    link_tool_results(trace.steps)
    if price is None:
        trace.warnings.append(
            f"model {model!r} has no price in prices.json; cost_usd is null, not 0"
        )
    for step in trace.steps:
        step.cost_usd = None if price is None else compute_cost(step.tokens, price)
        if price is not None and step.cost_usd is None:
            trace.warnings.append(
                f"step {step.step_index} (line {step.source_line}): a used token class has "
                "no rate in prices.json; cost_usd is null"
            )
    trace.totals = build_totals(trace.steps)
    return trace
