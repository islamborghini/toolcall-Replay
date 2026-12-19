from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from support import READ_PDF, REPO_ROOT, RUNS, run_cli

ISOLATE = RUNS / "isolate" / "read_pdf.json"
COMPARE = RUNS / "compare" / "read_pdf" / "comparison.json"
LOCK = RUNS / "vllm-0.22.1" / "requirements.lock"


def env_python(env_name: str, override: str) -> Path:
    value = os.environ.get(override)
    path = (
        Path(value).expanduser()
        if value
        else REPO_ROOT / ".venv-legacy" / "bin" / "python"
        if env_name == "legacy"
        else REPO_ROOT / ".venv-current" / "bin" / "python"
    )
    if not path.exists():
        pytest.skip(f"{env_name} vLLM environment not found at {path}")
    return path


def require_pytest(python: Path, env_name: str) -> None:
    proc = subprocess.run(
        [str(python), "-m", "pytest", "--version"],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"pytest is not installed in the {env_name} environment")


def test_exported_bundle_runs_without_debugger_on_both_builds(tmp_path) -> None:
    out = tmp_path / "exported"
    proc = run_cli(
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
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["status"] == "exported"
    assert result["files"] == [
        "fixture.json",
        "report.md",
        "requirements.lock",
        "test_repro.py",
    ]

    clean = tmp_path / "clean"
    shutil.copytree(out, clean)
    for path in clean.iterdir():
        text = path.read_text(encoding="utf-8")
        for marker in ("/Users/", "/private/", "/tmp/", "file://", str(tmp_path)):
            assert marker not in text, (path.name, marker)

    legacy = env_python("legacy", "TOOLCALL_REPLAY_LEGACY_PYTHON")
    require_pytest(legacy, "legacy")
    legacy_run = subprocess.run(
        [str(legacy), "-m", "pytest", "-q", "test_repro.py"],
        cwd=clean,
        text=True,
        capture_output=True,
        check=False,
    )
    legacy_output = legacy_run.stdout + legacy_run.stderr
    assert legacy_run.returncode == 1
    assert "FAILED test_repro.py::test_tool_call_arguments_parse_as_json_object" in legacy_output
    assert "FAILED test_repro.py::test_argument_types_match_tool_schema" in legacy_output
    assert "arguments for 'read_pdf' are not valid JSON" in legacy_output
    assert "raw arguments: '{\"page\": 1'" in legacy_output
    assert "vllm_legacy.ToolParser.extract_tool_calls_streaming" in legacy_output
    assert "2 failed" in legacy_output

    current = env_python("current", "TOOLCALL_REPLAY_CURRENT_PYTHON")
    require_pytest(current, "current")
    current_run = subprocess.run(
        [str(current), "-m", "pytest", "-q", "test_repro.py"],
        cwd=clean,
        text=True,
        capture_output=True,
        check=False,
    )
    assert current_run.returncode == 0, current_run.stdout + current_run.stderr
    assert "2 passed" in current_run.stdout

    fixture = json.loads((clean / "fixture.json").read_text(encoding="utf-8"))
    assert fixture["expected"]["calls"][0]["required_keys"] == ["page"]
    assert fixture["expected"]["calls"][0]["argument_types"] == {"page": "integer"}
    report = (clean / "report.md").read_text(encoding="utf-8")
    assert "Trial counts: 53 run of budget 96" in report
    assert "Stability: 3/3 fresh-state runs match" in report
