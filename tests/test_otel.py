from pathlib import Path

from fftrace.analysis import analyze
from fftrace.ingest_anthropic import parse_anthropic
from fftrace.otel import build_spans

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "traces" / "anthropic_sample.jsonl"


def test_one_span_per_step_with_genai_attributes():
    trace = analyze(parse_anthropic(SAMPLE))
    spans = build_spans(trace)
    assert len(spans) == len(trace.steps)
    run_tests = next(s for s in spans if s.attributes.get("gen_ai.tool.name") == "run_tests")
    assert run_tests.name == "execute_tool run_tests"
    assert run_tests.attributes["fftrace.tool.status"] == "error"
    assert run_tests.attributes["fftrace.latency_ms"] == 4000


def test_cache_reads_are_exported_as_their_own_attribute():
    trace = analyze(parse_anthropic(SAMPLE))
    spans = build_spans(trace)
    assert sum(s.attributes.get("gen_ai.usage.cache_read.input_tokens", 0) for s in spans) == 3700
