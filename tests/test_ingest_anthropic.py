import json
from pathlib import Path

import pytest

from fftrace.analysis import analyze
from fftrace.ingest_anthropic import parse_anthropic
from fftrace.ingest_common import FfTraceError

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "traces" / "anthropic_sample.jsonl"


def test_cached_tokens_are_kept_separate():
    trace = parse_anthropic(SAMPLE)
    assert sum(s.tokens.cached for s in trace.steps) == 3700
    assert sum(s.tokens.input for s in trace.steps) == 4500
    assert sum(s.tokens.output for s in trace.steps) == 300


def test_sample_has_one_ok_and_one_error_result():
    trace = parse_anthropic(SAMPLE)
    statuses = [s.tool_status for s in trace.steps if s.type == "tool_result"]
    assert statuses == ["ok", "error"]


def test_tool_call_ids_and_order_are_preserved():
    trace = parse_anthropic(SAMPLE)
    assert [s.tool_call_id for s in trace.steps if s.type == "tool_call"] == ["toolu_01A", "toolu_02B"]
    assert [s.step_index for s in trace.steps] == list(range(len(trace.steps)))


def test_signed_reasoning_is_stored_verbatim():
    trace = parse_anthropic(SAMPLE)
    reasoning = next(s for s in trace.steps if s.type == "reasoning")
    assert reasoning.content["type"] == "thinking"
    assert reasoning.content["signature"] == "EqQBCgIYAhIM-demo-signature"


def test_latency_is_derived_from_call_and_result_timestamps():
    trace = analyze(parse_anthropic(SAMPLE))
    calls = {s.tool_name: s for s in trace.steps if s.type == "tool_call"}
    assert calls["read_file"].latency_ms == 1000
    assert calls["run_tests"].latency_ms == 4000


def test_malformed_line_is_skipped_and_reported_with_line_number(tmp_path):
    good = json.dumps({"type": "message", "role": "user", "content": [{"type": "text", "text": "hi"}]})
    path = tmp_path / "bad.jsonl"
    path.write_text(f"{good}\n{{not json\n{good}\n", encoding="utf-8")
    trace = parse_anthropic(path)
    assert len(trace.steps) == 2
    assert any(":2:" in w and "malformed" in w for w in trace.warnings)


def test_missing_fields_default_to_unknown_and_zero(tmp_path):
    path = tmp_path / "sparse.jsonl"
    record = {"type": "message", "role": "assistant", "content": [{"type": "tool_use", "input": {"x": 1}}]}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    step = parse_anthropic(path).steps[0]
    assert step.tool_name == "unknown"
    assert step.tool_call_id is None
    assert step.tokens.total == 0
    assert step.tool_status == "unknown"


def test_empty_file_is_a_clear_error(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(FfTraceError, match="no usable"):
        parse_anthropic(path)
