from __future__ import annotations

import json
from pathlib import Path

import pytest

from support import READ_PDF, REPO_ROOT, RUNS, load_fixture, run_cli, write_json

ISOLATE = RUNS / "isolate" / "read_pdf.json"
COMPARE = RUNS / "compare" / "read_pdf" / "comparison.json"
LOCK = RUNS / "vllm-0.22.1" / "requirements.lock"
FORBIDDEN = ("/Users/", "/private/", "/tmp/", "/home/", "file://")


def export_demo(out: Path, *extra: object):
    return run_cli(
        "export",
        READ_PDF,
        "--out",
        out,
        "--isolate",
        ISOLATE,
        "--compare",
        COMPARE,
        "--lock",
        LOCK,
        *extra,
    )


def test_export_bundle_with_demo_results(tmp_path) -> None:
    out = tmp_path / "bundle"

    proc = export_demo(out, "--json")

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    result = json.loads(proc.stdout)
    assert result["command"] == "export"
    assert result["status"] == "exported"
    assert result["exit_code"] == 0
    assert result["error"] is None
    assert result["out_dir"] == "bundle"
    assert result["files"] == [
        "fixture.json",
        "report.md",
        "requirements.lock",
        "test_repro.py",
    ]
    assert result["trace"]["path"] == "read_pdf.json"
    assert result["expected"] == {
        "calls": [
            {
                "index": 0,
                "name": "read_pdf",
                "required_keys": ["page"],
                "argument_types": {"page": "integer"},
                "arguments": {"page": 1},
            }
        ]
    }
    verification = result["verification"]
    assert verification["test_file"] == "test_repro.py"
    assert verification["syntax_test"] == (
        "test_tool_call_arguments_parse_as_json_object"
    )
    assert verification["type_test"] == "test_argument_types_match_tool_schema"
    assert verification["command"] == "pytest -q test_repro.py"
    assert "legacy" in verification["interface_detection"]

    fixture_text = (out / "fixture.json").read_text(encoding="utf-8")
    test_text = (out / "test_repro.py").read_text(encoding="utf-8")
    report_text = (out / "report.md").read_text(encoding="utf-8")
    lock_text = (out / "requirements.lock").read_text(encoding="utf-8")

    fixture = json.loads(fixture_text)
    assert set(fixture) == {
        "schema_version",
        "parser",
        "tokenizer",
        "request",
        "chunks",
        "expected",
    }
    assert fixture["parser"] == "qwen3_coder"
    assert fixture["tokenizer"] == {
        "kind": "stub",
        "vocab": {"<tool_call>": 248058, "</tool_call>": 248059},
    }
    assert set(fixture["request"]) == {"model", "messages", "tool_choice", "tools"}
    assert fixture["request"]["tools"][0]["function"]["name"] == "read_pdf"
    assert [chunk["text"] for chunk in fixture["chunks"]] == [
        "\n\n<tool_call>",
        "\n<function=read_pdf>\n<",
        "parameter=page>\n1\n</",
        "parameter>\n</function>\n</tool_call>",
        "",
    ]
    assert [chunk["ids"] for chunk in fixture["chunks"]] == [
        [271, 248058],
        [198, 27, 1628, 86779, 38623, 29, 198, 27],
        [15704, 28, 2799, 29, 198, 16, 198, 510],
        [15704, 29, 198, 510, 1628, 29, 198, 248059],
        [248046],
    ]
    assert fixture["chunks"][-1]["finished"] is True
    assert "finished" not in fixture["chunks"][0]
    assert "observed" not in fixture_text
    assert "page" in fixture["expected"]["calls"][0]["required_keys"]

    compile(test_text, "test_repro.py", "exec")
    assert "toolcall_replay" not in test_text
    assert "def test_tool_call_arguments_parse_as_json_object" in test_text
    assert "def test_argument_types_match_tool_schema" in test_text
    assert "extract_tool_calls_streaming" in test_text
    assert "parse_delta" in test_text

    assert "# Tool-call replay regression: read_pdf" in report_text
    assert "Recorded observation (read from disk)" in report_text
    assert "INVALID_ARGUMENT_JSON" in report_text
    assert "raw arguments `'{\"page\": 1'`" in report_text
    assert "raw arguments `'{\"page\": 1}'`" in report_text
    assert "First emission difference: step 2" in report_text
    assert "Smallest boundary pair" in report_text
    assert "Trial counts: 53 run of budget 96" in report_text
    assert "tag-20" in report_text
    assert "Changed offsets: added [20], removed [] (distance 1)" in report_text
    assert "Stability: 3/3 fresh-state runs match -> stable `True`" in report_text
    assert "0decac0d96c42b49572498019f0a0e3600f50398" in report_text
    assert "a8f6a7ada58c7e1a999d4b01c9dfe496b40ae708" in report_text
    assert (
        "A parser-only replay cannot establish why a particular decoding method "
        "picked a grouping" in report_text
    )
    assert "do not export private traces" in report_text
    assert "VLLM_TARGET_DEVICE=empty uv pip install" in report_text

    assert lock_text == LOCK.read_text(encoding="utf-8")
    for name, text in {
        "fixture.json": fixture_text,
        "test_repro.py": test_text,
        "report.md": report_text,
        "requirements.lock": lock_text,
    }.items():
        for marker in FORBIDDEN:
            assert marker not in text, (name, marker)


def test_export_without_optional_inputs(tmp_path) -> None:
    out = tmp_path / "plain"

    proc = run_cli("export", READ_PDF, "--out", out, "--json")

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["files"] == ["fixture.json", "report.md", "test_repro.py"]
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "No replay measurement was attached" in report or (
        "no replay measurement was attached" in report
    )
    assert "### Replay comparison" not in report
    assert "### Smallest boundary pair" not in report
    assert "### Environment fingerprints" in report
    assert "None supplied" in report
    assert not (out / "requirements.lock").exists()


def test_export_human_output(tmp_path) -> None:
    out = tmp_path / "human"

    proc = export_demo(out)

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert "Exported regression bundle" in proc.stdout
    assert "Files: fixture.json, report.md, requirements.lock, test_repro.py" in proc.stdout
    assert "Expected: call 0 'read_pdf' {\"page\": 1}" in proc.stdout
    assert "pytest -q test_repro.py" in proc.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(proc.stdout)


def test_export_is_deterministic(tmp_path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    assert export_demo(first, "--json").returncode == 0
    assert export_demo(second, "--json").returncode == 0

    for name in ("fixture.json", "test_repro.py", "report.md", "requirements.lock"):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_export_trace_without_observed(tmp_path) -> None:
    data = load_fixture()
    data["observed"] = None
    data["kind"] = "synthetic"
    trace_path = write_json(tmp_path / "no-observed.json", data)
    out = tmp_path / "no-observed-out"

    proc = run_cli("export", trace_path, "--out", out, "--json")

    assert proc.returncode == 0, proc.stderr
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "no observed fragments" in report
    assert "Recorded observation (read from disk)" in report
    assert "No recorded observed fragments were supplied" in report


def test_export_error_cases(tmp_path) -> None:
    out = tmp_path / "err-out"

    bad_data = load_fixture()
    bad_data["observed"][0]["index"] = -1
    bad_trace = write_json(tmp_path / "bad.json", bad_data)
    proc = run_cli("export", bad_trace, "--out", out, "--json")
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "INVALID_TRACE"
    assert proc.stderr != ""

    no_expected = load_fixture()
    no_expected["expected"] = []
    no_expected_path = write_json(tmp_path / "no-expected.json", no_expected)
    proc = run_cli("export", no_expected_path, "--out", out, "--json")
    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["command"] == "export"
    assert result["error"]["code"] == "EXPORT_REQUIRES_EXPECTED"

    proc = run_cli(
        "export", READ_PDF, "--out", out, "--isolate", tmp_path / "missing.json", "--json"
    )
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "EXPORT_INPUT_INVALID"

    wrong_json = write_json(tmp_path / "wrong.json", {"command": "compare"})
    proc = run_cli(
        "export", READ_PDF, "--out", out, "--isolate", wrong_json, "--json"
    )
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "EXPORT_INPUT_INVALID"

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    proc = run_cli("export", READ_PDF, "--out", out, "--compare", broken, "--json")
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "EXPORT_INPUT_INVALID"

    unsafe_lock = tmp_path / "unsafe.lock"
    unsafe_lock.write_text(
        "vllm @ file:///Users/someone/vllm\npydantic==2.14.4\n", encoding="utf-8"
    )
    proc = run_cli(
        "export", READ_PDF, "--out", out, "--lock", unsafe_lock, "--json"
    )
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "UNSAFE_LOCK"

    private = json.loads(json.dumps(load_fixture()))
    private["observed"] = [
        {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""},
        {"step": 3, "index": 0, "arguments": "{"},
        {
            "step": 4,
            "index": 0,
            "arguments": '"page": 1, "note": "/Users/someone/secret"}',
        },
    ]
    private_path = write_json(tmp_path / "private.json", private)
    proc = run_cli("export", private_path, "--out", out, "--json")
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "EXPORT_PRIVATE_PATH"

    file_as_out = tmp_path / "file-as-out"
    file_as_out.write_text("x", encoding="utf-8")
    proc = run_cli("export", READ_PDF, "--out", file_as_out, "--json")
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "EXPORT_OUTPUT_ERROR"


def test_generated_test_template_has_no_trace_specific_literals() -> None:
    from toolcall_replay.export import TEST_TEMPLATE

    assert "read_pdf" not in TEST_TEMPLATE
    assert "248058" not in TEST_TEMPLATE
    assert "issues/45256" not in TEST_TEMPLATE
