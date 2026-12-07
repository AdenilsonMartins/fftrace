"""fftrace command line. Read-only: it parses files and prints results.

It never executes a tool, never calls a model, and never writes to the trace file.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from fftrace import __version__
from fftrace.analysis import analyze
from fftrace.ingest_anthropic import parse_anthropic
from fftrace.ingest_common import FfTraceError, iter_records
from fftrace.ingest_openai import parse_openai
from fftrace.ir import IR_VERSION, Trace
from fftrace.otel import export_otel

app = typer.Typer(
    help="fftrace: ffprobe for AI agents. Read-only inspection of agent traces.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console(soft_wrap=True)
err_console = Console(stderr=True, soft_wrap=True)

PARSERS: dict[str, Callable[[Path], Trace]] = {
    "anthropic": parse_anthropic,
    "openai": parse_openai,
}
OPENAI_ROLES = ("user", "system", "developer", "assistant", "tool")


def detect_provider(path: Path) -> str:
    """Pick a parser from the first valid record. Use --provider when detection is unsure."""
    for _, record in iter_records(path, []):
        if record.get("type") == "message":
            return "anthropic"
        if "choices" in record or record.get("role") in OPENAI_ROLES:
            return "openai"
        break
    raise FfTraceError(
        f"{path}: cannot detect the provider from the first record; pass --provider anthropic|openai"
    )


def load_trace(path: Path, provider: str) -> Trace:
    chosen = detect_provider(path) if provider == "auto" else provider
    if chosen not in PARSERS:
        raise FfTraceError(f"unknown provider {provider!r}; use anthropic, openai or auto")
    return analyze(PARSERS[chosen](path))


def render_table(trace: Trace) -> None:
    session = trace.session
    console.print(
        f"[bold]{escape(session.session_id)}[/bold]  provider={session.provider}  "
        f"model={escape(session.model)}  ir={trace.ir_version}"
    )
    table = Table(title="Steps")
    for name in ("#", "Type", "Tool", "Status", "In", "Out", "Cached", "Reasoning",
                 "Latency ms", "Cost USD"):
        table.add_column(name, justify="left" if name in ("Type", "Tool", "Status") else "right")
    for step in trace.steps:
        is_tool = step.type in ("tool_call", "tool_result")
        table.add_row(
            str(step.step_index),
            step.type,
            escape(step.tool_name or ""),
            step.tool_status if is_tool else "",
            f"{step.tokens.input:,}",
            f"{step.tokens.output:,}",
            f"{step.tokens.cached:,}",
            f"{step.tokens.reasoning:,}",
            "" if step.latency_ms is None else f"{step.latency_ms:,.0f}",
            "null" if step.cost_usd is None else f"{step.cost_usd:.6f}",
        )
    console.print(table)

    totals = trace.totals
    cost = "null" if totals.total_cost_usd is None else f"{totals.total_cost_usd:.6f}"
    console.print(
        f"Totals: tokens={totals.total_tokens:,}  cost_usd={cost}  "
        f"latency_ms={totals.total_latency_ms:,.0f}  tool_calls={totals.tool_calls_total}  "
        f"failed={totals.tool_calls_failed}"
    )
    if totals.loop_suspected:
        console.print(
            f"[bold red]Loop suspected: YES — {escape(totals.loop_tool or '')} "
            f"x{totals.loop_count}[/bold red]"
        )
    else:
        console.print("Loop suspected: no")


@app.command("inspect")
def inspect_command(
    trace_file: Annotated[Path, typer.Argument(help="JSONL trace file to inspect.")],
    output_format: Annotated[
        str, typer.Option("--format", help="Output format: table or json.")
    ] = "table",
    provider: Annotated[
        str, typer.Option("--provider", help="anthropic, openai, or auto to detect.")
    ] = "auto",
    export_otel_path: Annotated[
        Path | None,
        typer.Option("--export-otel", help="Write one OpenTelemetry span per step to this file."),
    ] = None,
) -> None:
    """Inspect a trace: tokens, cost, latency, tool calls and loop detection."""
    if output_format not in ("table", "json"):
        raise typer.BadParameter("must be 'table' or 'json'", param_hint="--format")

    try:
        trace = load_trace(trace_file, provider)
        if output_format == "json":
            typer.echo(trace.model_dump_json(indent=2))
        else:
            render_table(trace)
        for warning in trace.warnings:
            err_console.print(f"[yellow]warning:[/yellow] {escape(warning)}")
        if export_otel_path is not None:
            count = export_otel(trace, export_otel_path)
            err_console.print(f"wrote {count} spans to {escape(str(export_otel_path))}")
    except FfTraceError as exc:
        err_console.print(f"[red]error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    except OSError as exc:
        err_console.print(f"[red]error:[/red] cannot write output: {escape(str(exc))}")
        raise typer.Exit(code=1) from exc


@app.command("version")
def version_command() -> None:
    """Print the fftrace version and the IR version it produces."""
    typer.echo(f"fftrace {__version__} (IR {IR_VERSION})")


if __name__ == "__main__":
    app()
