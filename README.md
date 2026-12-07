# fftrace

fftrace is "ffprobe for AI agents": a read-only CLI that tells you, in seconds, what an agent
session cost, where it was slow, which tool calls failed, and whether the agent looped.
It reads JSONL traces from Anthropic and OpenAI and never runs a tool or calls a model.

> One-liner: a CLI kit, the FFmpeg of AI agents — it inspects, runs and limits agent sessions.
> No video involved: only the FFmpeg model (composable CLI, open format, small tools that do one thing well).

## Install

```bash
uv sync
uv run fftrace --help
```

Dependencies: Typer and Rich (CLI and tables), Pydantic (IR validation), and the OpenTelemetry
SDK (span export, needed for `--export-otel`).

## Usage

```bash
# 1. Human-readable summary (default table)
uv run fftrace inspect examples/traces/anthropic_sample.jsonl

# 2. Machine-readable IR as JSON
uv run fftrace inspect examples/traces/openai_sample.jsonl --format json

# 3. OpenTelemetry spans, one per step
uv run fftrace inspect examples/traces/anthropic_sample.jsonl --export-otel otel.json
```

## Real output (captured from the included samples)

Anthropic sample — 8 steps, 2 tool calls, 1 failed, no loop:

```
Totals: tokens=8,500  cost_usd=0.019110  latency_ms=5,000  tool_calls=2  failed=1
Loop suspected: no
```

OpenAI sample — 8 steps, loop of the same tool call 3 times:

```
Totals: tokens=5,870  cost_usd=0.002615  latency_ms=3,000  tool_calls=3  failed=1
Loop suspected: YES — read_file x3
```

The full table shows per-step tokens (input / output / cached / reasoning), latency and cost.
Column widths depend on your terminal; the Totals lines above are the exact values the tests verify.

Warnings (malformed lines, unknown models) go to stderr with the file and line number.
An unknown model prints `cost_usd=null` with a warning, never 0.

## What you get

- Token and cost accounting, including cached and reasoning tokens.
- Per-step latency.
- Tool-call status (ok / error / unknown).
- Loop detection: the same tool call with the same arguments, repeated 3+ times.
- OpenTelemetry export, one span per step.

## Input

JSONL traces from Anthropic and OpenAI, normalized into a documented,
versioned canonical intermediate representation (`IR.md`, IR 1.0).
Cost uses a versioned price table (`src/fftrace/prices.json`, version 2026.12.2).

Prices include `claude-sonnet-5-5` ($2.00 in / $10.00 out / $0.10 cached / $2.50 cache-write).
`claude-sonnet-4-5` is kept for old traces but retired on 2026-11-30 — use 5.5 for new traces.
Verify prices against the official pricing pages before relying on cost figures.

## What fftrace does NOT do

- No transcoding between providers.
- No sandbox: it never runs tools, code, or commands from the trace.
- No agent execution: it does not change agent behaviour or call any model or API.
- No network access at runtime. Analysis is offline from the input files.
- No TUI and no ffagent or ffsandbox features in V1.

## Development

```bash
uv sync
uv run pytest -q   # 40 tests
uv run ruff check src tests
```

## Roadmap (out of scope for V0.1)

`ffagent` — a bounded runner (`--max-steps`, `--max-cost`, `--allow-tools`) — and
`ffsandbox` are planned next steps, not part of this release.

## Where the FFmpeg analogy breaks

LLM replay is never bit-for-bit: same prompt, different run.
So `fftrace` detects cost, latency, loops and failures — it does not promise
deterministic reproduction.
