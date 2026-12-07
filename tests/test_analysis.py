from pathlib import Path

import pytest

from fftrace.analysis import analyze, compute_cost, detect_loops, find_price
from fftrace.ingest_anthropic import parse_anthropic
from fftrace.ingest_openai import parse_openai
from fftrace.ir import Session, Step, Tokens, Trace

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "traces"


def manual_trace(model: str, steps: list[Step]) -> Trace:
    session = Session(session_id="manual", provider="openai", model=model)
    return Trace(session=session, steps=steps)


def call(index: int, name: str, args: dict) -> Step:
    return Step(step_index=index, source_line=index + 1, type="tool_call",
                tool_name=name, tool_call_id=f"id{index}", tool_arguments=args)


def test_openai_sample_flags_the_three_identical_calls_as_a_loop():
    trace = analyze(parse_openai(EXAMPLES / "openai_sample.jsonl"))
    assert trace.totals.loop_suspected is True
    assert trace.totals.loop_tool == "read_file"
    assert trace.totals.loop_count == 3


def test_two_identical_calls_are_not_a_loop():
    steps = [call(0, "read_file", {"path": "a"}), call(1, "read_file", {"path": "a"})]
    assert detect_loops(steps) == (False, None, 0)


def test_argument_key_order_does_not_hide_a_loop():
    steps = [
        call(0, "edit", {"a": 1, "b": 2}),
        call(1, "edit", {"b": 2, "a": 1}),
        call(2, "edit", {"a": 1, "b": 2}),
    ]
    assert detect_loops(steps) == (True, "edit", 3)


def test_missing_price_gives_null_cost_and_a_warning_not_zero():
    steps = [Step(step_index=0, source_line=1, type="text", tokens=Tokens(input=10))]
    trace = analyze(manual_trace("mystery-model-1", steps), prices={"models": {}})
    assert trace.steps[0].cost_usd is None
    assert trace.totals.total_cost_usd is None
    assert any("no price" in w for w in trace.warnings)


def test_cost_formula_uses_per_million_rates():
    price = {"price_input": 3.0, "price_output": 15.0}
    tokens = Tokens(input=1_000_000, output=1_000_000)
    assert compute_cost(tokens, price) == pytest.approx(18.0)


def test_cached_and_reasoning_tokens_are_priced_separately():
    price = {"price_input": 0.0, "price_output": 0.0, "price_cached": 0.3, "price_reasoning": 2.0}
    tokens = Tokens(cached=1_000_000, reasoning=1_000_000)
    assert compute_cost(tokens, price) == pytest.approx(2.3)


def test_missing_rate_for_a_used_token_class_is_null():
    price = {"price_input": 1.0, "price_output": 1.0}  # no price_cached
    assert compute_cost(Tokens(cached=5), price) is None


def test_dated_model_snapshot_matches_its_family_price():
    models = {"gpt-5": {"price_input": 1.0}, "gpt-5-mini": {"price_input": 0.25}}
    assert find_price(models, "gpt-5-mini-2025-08-07") == {"price_input": 0.25}


def test_anthropic_sample_totals():
    trace = analyze(parse_anthropic(EXAMPLES / "anthropic_sample.jsonl"))
    assert trace.totals.total_tokens == 8500
    assert trace.totals.total_cost_usd == pytest.approx(0.01911)
    assert trace.totals.total_latency_ms == 5000
    assert trace.totals.tool_calls_total == 2
    assert trace.totals.tool_calls_failed == 1
    assert trace.totals.loop_suspected is False


def test_openai_sample_totals():
    trace = analyze(parse_openai(EXAMPLES / "openai_sample.jsonl"))
    assert trace.totals.total_tokens == 5870
    assert trace.totals.total_cost_usd == pytest.approx(0.002615)
    assert trace.totals.total_latency_ms == 3000
    assert trace.totals.tool_calls_failed == 1


def test_sonnet_5_5_price_is_in_prices_json():
    # Sonnet 4.5 retired 2026-11-30; 5.5 is the replacement: $2 in / $10 out / $0.10 cached / $2.50 cache-write (5-min).
    from fftrace.analysis import load_prices

    models = load_prices()["models"]
    assert models["claude-sonnet-5-5"] == {
        "price_input": 2.00,
        "price_output": 10.00,
        "price_cached": 0.10,
        "price_cache_write": 2.50,
    }
    assert find_price(models, "claude-sonnet-5-5") == models["claude-sonnet-5-5"]
    steps = [Step(step_index=0, source_line=1, type="text",
                  tokens=Tokens(input=1_000_000, output=1_000_000, cached=1_000_000))]
    trace = analyze(manual_trace("claude-sonnet-5-5", steps))
    assert trace.totals.total_cost_usd == pytest.approx(12.10)
