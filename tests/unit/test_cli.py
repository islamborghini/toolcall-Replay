from __future__ import annotations

import json
import sys
from pathlib import Path

from support import (
    INTERLEAVED,
    READ_PDF,
    READ_PDF_PASSING,
    READ_PDF_STRING_PAGE,
    REPO_ROOT,
    load_fixture,
    run_cli,
    write_json,
)


def test_inspect_json_output_for_published_failure() -> None:
    proc = run_cli("inspect", "--json", READ_PDF)

    assert proc.returncode == 1
    assert proc.stderr == ""
    assert proc.stdout.strip().count("\n") == 0
    result = json.loads(proc.stdout)

    assert result["schema_version"] == 1
    assert result["tool"] == "toolcall-replay"
    assert result["command"] == "inspect"
    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert result["evidence"] == "recorded"
    assert result["trace"]["path"] == str(READ_PDF)
    assert result["trace"]["steps"] == 5
    assert result["trace"]["complete"] is True
    assert result["trace"]["engine"]["reported_version"] == "0.22.1"
    assert [f["code"] for f in result["findings"]] == ["INVALID_ARGUMENT_JSON"]
    assert result["calls"][0]["arguments"] == '{"page": 1'
    assert result["calls"][0]["name"] == "read_pdf"


def test_inspect_human_output_for_published_failure() -> None:
    proc = run_cli("inspect", READ_PDF)

    assert proc.returncode == 1
    assert proc.stderr == ""
    out = proc.stdout
    assert "Evidence: recorded" in out
    assert "read from disk" in out
    assert "no parser was executed" in out
    assert "read_pdf" in out
    assert 'arguments (raw): {"page": 1' in out
    assert 'arguments (escaped): "{\\"page\\": 1"' in out
    assert "JSON: FAIL" in out
    assert "INVALID_ARGUMENT_JSON" in out
    assert "Result: FAIL" in out
    assert "exit 1" in out


def test_inspect_passing_control_exits_zero() -> None:
    human = run_cli("inspect", READ_PDF_PASSING)
    assert human.returncode == 0
    assert "Result: PASS" in human.stdout
    assert "exit 0" in human.stdout
    assert "Evidence: synthetic" in human.stdout
    assert "read from disk" not in human.stdout

    proc = run_cli("inspect", "--json", READ_PDF_PASSING)
    assert proc.returncode == 0
    result = json.loads(proc.stdout)
    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["evidence"] == "synthetic"
    assert result["findings"] == []
    assert result["calls"][0]["arguments"] == '{"page": 1}'


def test_inspect_string_page_exits_one_with_both_findings() -> None:
    proc = run_cli("inspect", "--json", READ_PDF_STRING_PAGE)

    assert proc.returncode == 1
    result = json.loads(proc.stdout)
    assert [f["code"] for f in result["findings"]] == [
        "SCHEMA_MISMATCH",
        "EXPECTED_VALUE_MISMATCH",
    ]
    assert result["calls"][0]["checks"]["json"] == "pass"


def test_inspect_interleaved_fixture_passes() -> None:
    proc = run_cli("inspect", "--json", INTERLEAVED)

    assert proc.returncode == 0
    result = json.loads(proc.stdout)
    assert result["status"] == "pass"
    assert result["evidence"] == "synthetic"
    assert [c["name"] for c in result["calls"]] == ["read_pdf", "search"]
    assert result["calls"][0]["json"]["value"]["note"] == 'café ☕ "quoted"'
    assert result["calls"][1]["json"]["value"]["query"] == 'naïve "tools"'


def test_truncated_trace_file_exits_two(tmp_path) -> None:
    path = tmp_path / "truncated.json"
    path.write_text('{"schema_version": 1, "chunks": [', encoding="utf-8")

    human = run_cli("inspect", path)
    assert human.returncode == 2
    assert human.stdout == ""
    assert "INVALID_TRACE_JSON" in human.stderr

    proc = run_cli("inspect", "--json", path)
    assert proc.returncode == 2
    assert proc.stderr != ""
    result = json.loads(proc.stdout)
    assert result["status"] == "invalid"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["error"]["code"] == "INVALID_TRACE_JSON"
    assert result["trace"]["path"] == str(path)
    assert result["findings"] == []


def test_invalid_index_exits_two(tmp_path) -> None:
    data = load_fixture()
    data["observed"][0]["index"] = -1
    path = write_json(tmp_path / "bad-index.json", data)

    proc = run_cli("inspect", "--json", path)

    assert proc.returncode == 2
    assert proc.stderr != ""
    result = json.loads(proc.stdout)
    assert result["status"] == "invalid"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "INVALID_TRACE"
    assert "index" in result["error"]["message"].lower()

    human = run_cli("inspect", path)
    assert human.returncode == 2
    assert human.stdout == ""
    assert "INVALID_TRACE" in human.stderr


def test_non_contiguous_index_exits_two(tmp_path) -> None:
    data = load_fixture()
    for event in data["observed"]:
        event["index"] = 2
    path = write_json(tmp_path / "gap-index.json", data)

    proc = run_cli("inspect", "--json", path)

    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["error"]["code"] == "INVALID_TRACE"
    assert "index" in result["error"]["message"].lower()


def test_incomplete_trace_exits_two(tmp_path) -> None:
    data = load_fixture()
    del data["chunks"][-1]["finished"]
    path = write_json(tmp_path / "incomplete.json", data)

    proc = run_cli("inspect", "--json", path)
    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["trace"]["complete"] is False
    assert result["calls"][0]["arguments"] == '{"page": 1'

    human = run_cli("inspect", path)
    assert human.returncode == 2
    assert "INCOMPLETE" in human.stdout
    assert "INCOMPLETE_TRACE" in human.stdout
    assert "exit 2" in human.stdout


def test_missing_observed_layer_exits_two(tmp_path) -> None:
    data = load_fixture()
    data["observed"] = None
    path = write_json(tmp_path / "no-observed.json", data)

    proc = run_cli("inspect", "--json", path)

    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["error"]["code"] == "MISSING_OBSERVED_FRAGMENTS"


def test_nonexistent_file_exits_two(tmp_path) -> None:
    missing = tmp_path / "missing.json"

    human = run_cli("inspect", missing)
    assert human.returncode == 2
    assert human.stdout == ""
    assert "TRACE_NOT_FOUND" in human.stderr

    proc = run_cli("inspect", "--json", missing)
    assert proc.returncode == 2
    assert proc.stderr != ""
    result = json.loads(proc.stdout)
    assert result["status"] == "invalid"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "TRACE_NOT_FOUND"


def test_inspect_human_and_json_are_mutually_exclusive_output_modes() -> None:
    human = run_cli("inspect", READ_PDF_PASSING)
    assert human.returncode == 0
    assert "{" in human.stdout
    assert '"status": "pass"' not in human.stdout

    machine = run_cli("inspect", "--json", READ_PDF_PASSING)
    assert machine.returncode == 0
    assert json.loads(machine.stdout)["status"] == "pass"


def test_help_and_missing_arguments() -> None:
    help_proc = run_cli("--help")
    assert help_proc.returncode == 0
    assert "inspect" in help_proc.stdout

    missing = run_cli("inspect")
    assert missing.returncode == 2

    unknown = run_cli("frobnicate")
    assert unknown.returncode == 2


def test_console_entry_point_is_installed() -> None:
    script = Path(sys.executable).parent / "toolcall-replay"
    if not script.exists():
        import pytest

        pytest.fail(f"console script not installed at {script}; run `uv sync`")

    import subprocess

    proc = subprocess.run(
        [str(script), "inspect", "--json", str(READ_PDF)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["status"] == "fail"
    assert proc.stderr == ""


def test_pyproject_declares_console_script() -> None:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "toolcall-replay" in text
    assert "toolcall_replay.cli:main" in text
