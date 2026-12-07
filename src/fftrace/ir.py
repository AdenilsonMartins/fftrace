"""Canonical, versioned Intermediate Representation (IR) for agent traces. See IR.md."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

IR_VERSION = "1.0"

Provider = Literal["anthropic", "openai"]
StepType = Literal["text", "reasoning", "tool_call", "tool_result", "error"]
ToolStatus = Literal["ok", "error", "unknown"]


class Tokens(BaseModel):
    """Token counts for one step. See IR.md for how each provider maps onto these fields."""

    input: int = 0  # uncached input tokens
    output: int = 0  # non-reasoning output tokens
    cached: int = 0  # input tokens served from the prompt cache
    reasoning: int = 0  # reasoning tokens (OpenAI only; Anthropic reports them inside output)
    cache_write: int = 0  # tokens written to the prompt cache (Anthropic only)

    @property
    def total(self) -> int:
        return self.input + self.output + self.cached + self.reasoning + self.cache_write


class Step(BaseModel):
    step_index: int
    source_line: int
    type: StepType
    role: str = "unknown"
    content: Any = None  # text, or the verbatim provider block for reasoning
    tool_name: str | None = None
    tool_call_id: str | None = None
    tool_arguments: dict[str, Any] | None = None
    tool_status: ToolStatus = "unknown"
    timestamp: datetime | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None  # None means "cannot be priced", never 0 by accident
    cache_control: bool = False
    tokens: Tokens = Field(default_factory=Tokens)


class Session(BaseModel):
    session_id: str
    provider: Provider
    model: str = "unknown"
    started_at: datetime | None = None
    ended_at: datetime | None = None


class Totals(BaseModel):
    total_tokens: int = 0
    total_cost_usd: float | None = None  # None if any step could not be priced
    total_latency_ms: float = 0.0
    tool_calls_total: int = 0
    tool_calls_failed: int = 0
    loop_suspected: bool = False
    loop_tool: str | None = None
    loop_count: int = 0


class Trace(BaseModel):
    ir_version: str = IR_VERSION
    session: Session
    steps: list[Step] = Field(default_factory=list)
    totals: Totals = Field(default_factory=Totals)
    warnings: list[str] = Field(default_factory=list)
