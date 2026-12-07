import pytest
from pydantic import ValidationError

from fftrace.ir import IR_VERSION, Session, Step, Tokens, Trace


def test_ir_version_is_1_0():
    trace = Trace(session=Session(session_id="s", provider="openai"))
    assert trace.ir_version == IR_VERSION == "1.0"


def test_tokens_total_includes_cached_and_reasoning():
    tokens = Tokens(input=10, output=5, cached=7, reasoning=3, cache_write=2)
    assert tokens.total == 27


def test_unknown_status_is_the_default():
    step = Step(step_index=0, source_line=1, type="tool_result")
    assert step.tool_status == "unknown"
    assert step.cost_usd is None


def test_invalid_step_type_is_rejected():
    with pytest.raises(ValidationError):
        Step(step_index=0, source_line=1, type="banana")
