import json
from pathlib import Path

import pytest

from fftrace.ingest_common import FfTraceError
from fftrace.ingest_openai import parse_openai

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "traces" / "openai_sample.jsonl"


def test_tool_call_ids_are_preserved():
    trace = parse_openai(SAMPLE)
    assert [s.tool_call_id for s in trace.steps if s.type == "tool_call"] == ["call_1", "call_2", "call_3"]


def test_string_and_object_arguments_are_normalized_the_same_way():
    trace = parse_openai(SAMPLE)
    args = [s.tool_arguments for s in trace.steps if s.type == "tool_call"]
    assert args == [{"path": "build.log"}, {"path": "build.log"}, {"path": "build.log"}]


def test_cached_and_reasoning_tokens_are_split_without_double_counting():
    first_completion = parse_openai(SAMPLE).steps[1]
    assert first_completion.tokens.input == 300  # 900 prompt - 600 cached
    assert first_completion.tokens.cached == 600
    assert first_completion.tokens.output == 80  # 400 completion - 320 reasoning
    assert first_completion.tokens.reasoning == 320


def test_explicit_tool_error_flag_is_read():
    trace = parse_openai(SAMPLE)
    results = [s for s in trace.steps if s.type == "tool_result"]
    assert [r.tool_status for r in results] == ["unknown", "error", "unknown"]


def test_invalid_argument_json_is_kept_raw_with_warning(tmp_path):
    path = tmp_path / "raw.jsonl"
    record = {
        "created": 1765101600,
        "choices": [{"message": {"role": "assistant", "tool_calls": [
            {"id": "call_x", "function": {"name": "read_file", "arguments": "{oops"}}
        ]}}],
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    trace = parse_openai(path)
    assert trace.steps[0].tool_arguments == {"_raw": "{oops"}
    assert any("not valid JSON" in w for w in trace.warnings)


def test_malformed_line_is_skipped_and_reported(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"role":"user","content":"hi"}\n[1,2\n', encoding="utf-8")
    trace = parse_openai(path)
    assert len(trace.steps) == 1
    assert any(":2:" in w and "malformed" in w for w in trace.warnings)


def test_unsupported_record_is_skipped_with_warning(tmp_path):
    path = tmp_path / "odd.jsonl"
    path.write_text('{"hello":"world"}\n{"role":"user","content":"hi"}\n', encoding="utf-8")
    trace = parse_openai(path)
    assert len(trace.steps) == 1
    assert any(":1:" in w for w in trace.warnings)


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FfTraceError, match="file not found"):
        parse_openai(tmp_path / "nope.jsonl")
