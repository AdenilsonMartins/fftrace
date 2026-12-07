import json
from pathlib import Path

from typer.testing import CliRunner

from fftrace.cli import app

runner = CliRunner()
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "traces"
OPENAI_SAMPLE = EXAMPLES / "openai_sample.jsonl"


def test_help_works():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "inspect" in result.output


def test_table_output_flags_the_loop():
    result = runner.invoke(app, ["inspect", str(OPENAI_SAMPLE)])
    assert result.exit_code == 0
    assert "Loop suspected: YES" in result.output
    assert "read_file x3" in result.output


def test_json_output_is_valid_and_has_ir_version():
    result = runner.invoke(app, ["inspect", str(OPENAI_SAMPLE), "--format", "json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["ir_version"] == "1.0"
    assert data["totals"]["loop_suspected"] is True


def test_missing_file_gives_a_helpful_error():
    result = runner.invoke(app, ["inspect", "does-not-exist.jsonl"])
    assert result.exit_code == 1
    assert "file not found" in result.output


def test_malformed_line_is_reported_with_its_line_number(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        '{"type":"message","role":"user","content":[{"type":"text","text":"hi"}]}\n{bad\n',
        encoding="utf-8",
    )
    result = runner.invoke(app, ["inspect", str(path)])
    assert result.exit_code == 0
    assert f"{path}:2" in result.output


def test_export_otel_writes_one_span_per_step(tmp_path):
    out = tmp_path / "otel.json"
    result = runner.invoke(app, ["inspect", str(OPENAI_SAMPLE), "--export-otel", str(out)])
    assert result.exit_code == 0
    spans = json.loads(out.read_text(encoding="utf-8"))
    assert len(spans) == 8


def test_version_command():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "IR 1.0" in result.output
