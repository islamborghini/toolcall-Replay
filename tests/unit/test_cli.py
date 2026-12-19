from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from support import (
    INTERLEAVED,
    READ_PDF,
    READ_PDF_PASSING,
    READ_PDF_STRING_PAGE,
    REPO_ROOT,
    load_fixture,
    run_cli,
    subprocess_env,
    write_json,
)


def strict_json_loads(text: str):
    def reject(name: str):
        raise ValueError(f"{name} is not valid JSON")

    return json.loads(text, parse_constant=reject)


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
    with pytest.raises(json.JSONDecodeError):
        json.loads(human.stdout)

    machine = run_cli("inspect", "--json", READ_PDF_PASSING)
    assert machine.returncode == 0
    assert json.loads(machine.stdout)["status"] == "pass"


def test_human_output_handles_expected_call_without_arguments(tmp_path) -> None:
    data = load_fixture(READ_PDF_PASSING)
    data["expected"] = [{"index": 0, "name": "read_pdf"}]
    path = write_json(tmp_path / "name-only.json", data)

    human = run_cli("inspect", path)
    assert human.returncode == 0, human.stderr
    assert "Result: PASS" in human.stdout
    assert "no expected arguments" in human.stdout
    assert human.stderr == ""

    machine = run_cli("inspect", "--json", path)
    assert machine.returncode == 0
    result = json.loads(machine.stdout)
    assert result["calls"][0]["expected"] == {"index": 0, "name": "read_pdf"}
    assert result["checks"]["expected_values"]["status"] == "skipped"


def test_non_standard_json_constants_are_invalid_arguments(tmp_path) -> None:
    for raw_arguments, needle in (
        ('{"page": NaN}', "NaN"),
        ('{"page": Infinity}', "Infinity"),
        ('{"page": 1e400}', "non-finite"),
    ):
        data = load_fixture(READ_PDF_PASSING)
        data["observed"] = [
            {"step": 2, "index": 0, "name": "read_pdf"},
            {"step": 3, "index": 0, "arguments": raw_arguments},
        ]
        path = write_json(tmp_path / "constant.json", data)

        proc = run_cli("inspect", "--json", path)
        assert proc.returncode == 1
        result = strict_json_loads(proc.stdout)
        assert [f["code"] for f in result["findings"]] == ["INVALID_ARGUMENT_JSON"]
        assert result["calls"][0]["json"]["valid"] is False
        assert result["calls"][0]["json"]["reason"] == "syntax"
        assert needle in result["calls"][0]["json"]["error"]

        human = run_cli("inspect", path)
        assert human.returncode == 1
        assert "JSON: FAIL" in human.stdout


def test_lone_surrogates_do_not_crash_human_or_json_output(tmp_path) -> None:
    data = load_fixture(READ_PDF_PASSING)
    data["source"] = "source with lone surrogate \ud800"
    data["observed"][-1]["arguments"] = '"page": "\\ud800"}'
    raw = json.dumps(data, ensure_ascii=True)
    path = tmp_path / "surrogate.json"
    path.write_text(raw, encoding="utf-8")

    machine = run_cli("inspect", "--json", path)
    assert machine.returncode == 1
    result = strict_json_loads(machine.stdout)
    assert result["calls"][0]["json"]["valid"] is True
    assert "SCHEMA_MISMATCH" in [f["code"] for f in result["findings"]]

    human = run_cli("inspect", path)
    assert human.returncode == 1
    assert "Result: FAIL" in human.stdout
    assert "Traceback" not in human.stderr


def test_deeply_nested_trace_file_exits_two(tmp_path) -> None:
    path = tmp_path / "deep.json"
    path.write_text("[" * 100000 + "]" * 100000, encoding="utf-8")

    proc = run_cli("inspect", "--json", path)
    assert proc.returncode == 2
    result = strict_json_loads(proc.stdout)
    assert result["status"] == "invalid"
    assert result["error"]["code"] == "INVALID_TRACE_JSON"


def test_deeply_nested_arguments_are_an_invalid_json_finding(tmp_path) -> None:
    data = load_fixture(READ_PDF_PASSING)
    data["observed"] = [
        {"step": 2, "index": 0, "name": "read_pdf"},
        {"step": 3, "index": 0, "arguments": "[" * 60000},
    ]
    path = write_json(tmp_path / "deep-args.json", data)

    proc = run_cli("inspect", "--json", path)
    assert proc.returncode == 1
    result = strict_json_loads(proc.stdout)
    assert [f["code"] for f in result["findings"]] == ["INVALID_ARGUMENT_JSON"]
    assert result["calls"][0]["json"]["valid"] is False
    assert "nested too deeply" in result["calls"][0]["json"]["error"]


def test_dangling_schema_ref_is_reported_not_a_crash(tmp_path) -> None:
    data = load_fixture(READ_PDF_PASSING)
    schema = data["request"]["tools"][0]["function"]["parameters"]
    schema["properties"]["page"] = {"$ref": "#/defs/nope"}
    path = write_json(tmp_path / "bad-ref.json", data)

    proc = run_cli("inspect", "--json", path)
    assert proc.returncode == 1, proc.stderr
    result = strict_json_loads(proc.stdout)
    assert "INVALID_TOOL_SCHEMA" in [f["code"] for f in result["findings"]]
    assert "Traceback" not in proc.stderr

    human = run_cli("inspect", path)
    assert human.returncode == 1
    assert "INVALID_TOOL_SCHEMA" in human.stdout
    assert "Traceback" not in human.stderr


def test_help_and_missing_arguments() -> None:
    help_proc = run_cli("--help")
    assert help_proc.returncode == 0
    assert "inspect" in help_proc.stdout

    missing = run_cli("inspect")
    assert missing.returncode == 2

    unknown = run_cli("frobnicate")
    assert unknown.returncode == 2


def test_console_entry_point_is_installed() -> None:
    candidates = [
        Path(sys.executable).parent / "toolcall-replay",
        REPO_ROOT / ".venv" / "bin" / "toolcall-replay",
    ]
    script = next((path for path in candidates if path.exists()), None)
    if script is None:
        pytest.skip("console script not installed; run `uv sync`")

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
