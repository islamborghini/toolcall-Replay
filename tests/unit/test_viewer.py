from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from support import READ_PDF, REPO_ROOT, RUNS, run_cli, write_json

ISOLATE = RUNS / "isolate" / "read_pdf.json"
COMPARE = RUNS / "compare" / "read_pdf" / "comparison.json"
EXPORT_DIR = REPO_ROOT / "exports" / "read_pdf"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def viewer_args(out: Path, *extra: object) -> list[object]:
    return [
        "visualize",
        "--isolate",
        ISOLATE,
        "--compare",
        COMPARE,
        "--export",
        EXPORT_DIR,
        "--out",
        out,
        *extra,
    ]


def extract_data(html: str) -> dict:
    match = re.search(
        r'<script type="application/json" id="viewer-data">(.*?)</script>',
        html,
        re.S,
    )
    assert match is not None
    return json.loads(match.group(1))


def test_viewer_generation_is_self_contained_and_embeds_precomputed_trials(
    tmp_path,
) -> None:
    out = tmp_path / "viewer.html"

    proc = run_cli(*viewer_args(out, "--json"))

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    result = json.loads(proc.stdout)
    assert result["command"] == "visualize"
    assert result["status"] == "generated"
    assert result["exit_code"] == 0
    assert result["error"] is None
    assert result["out_file"] == out.name
    assert result["runs"] == 55
    assert result["boundary_offsets"] == 26
    assert result["defaults"] == {"a": "recorded", "b": "tag-20"}
    assert result["artifacts"] == [
        "fixture.json",
        "report.md",
        "requirements.lock",
        "test_repro.py",
    ]
    assert result["offline"] is True
    assert any("vllm-0.22.1" in rev for rev in result["source_revisions"])
    assert any("vllm-current" in rev for rev in result["source_revisions"])
    assert result["bytes"] == len(out.read_bytes())

    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    assert html.rstrip().endswith("</html>")
    for marker in (
        "<script src",
        "<link ",
        "@import",
        "url(http",
        "fetch(",
        "XMLHttpRequest",
        "innerHTML",
        "outerHTML",
        "document.write",
    ):
        assert marker not in html, marker
    non_data_html = re.sub(
        r'<script type="application/json" id="viewer-data">.*?</script>',
        "",
        html,
        flags=re.S,
    )
    assert "http://" not in non_data_html
    assert "https://" not in non_data_html

    for control in (
        'id="run-a"',
        'id="run-b"',
        'id="token-strip"',
        'id="boundary-rail"',
        'id="step-list"',
        'id="step-detail"',
        'id="diff-raw"',
        'id="diff-semantic"',
        'id="comparison-panel"',
        'id="copy-command"',
        'id="download-test"',
        'id="open-report"',
        'id="report-dialog"',
    ):
        assert control in html, control
    for script_marker in (
        "textContent",
        "ArrowRight",
        "ArrowLeft",
        "aria-current",
        "JSON.parse",
        "Boundary rail",
        "Partial JSON at step",
        "Final JSON",
        "Intermediate partial JSON",
    ):
        assert script_marker in html, script_marker

    data = extract_data(html)
    runs = {run["id"]: run for run in data["runs"]}
    assert {"recorded", "tag-20", "build-left", "build-right"} <= set(runs)
    recorded = runs["recorded"]
    assert recorded["outcome"] == "fail"
    assert recorded["findings"] == ["INVALID_ARGUMENT_JSON"]
    assert recorded["json_verdict"] == "fail"
    assert recorded["schema_verdict"] == "skipped"
    assert recorded["chunks"][3]["text"] == "parameter>\n</function>\n</tool_call>"
    assert any(e.get("arguments") == '"page": 1' for e in recorded["events"])

    passing = runs["tag-20"]
    assert passing["outcome"] == "pass"
    assert passing["findings"] == []
    assert passing["json_verdict"] == "pass"
    assert passing["schema_verdict"] == "pass"
    assert passing["boundaries"] == [2, 10, 18, 20, 26]
    assert passing["changed_offsets"] == [20]
    assert passing["calls"][0]["arguments"] == '{"page": 1}'
    assert passing["calls"][0]["value"] == {"page": 1}
    assert passing["events"][-1] == {"step": 5, "index": 0, "arguments": "}"}

    build_left = runs["build-left"]
    build_right = runs["build-right"]
    assert build_left["outcome"] == "fail"
    assert build_left["json_verdict"] == "fail"
    assert build_left["schema_verdict"] == "skipped"
    assert build_left["kind"] == "build_comparison"
    assert build_right["outcome"] == "pass"
    assert build_right["json_verdict"] == "pass"
    assert build_right["schema_verdict"] == "pass"
    assert build_right["calls"][0]["arguments"] == '{"page": 1}'
    assert build_right["calls"][0]["value"] == {"page": 1}

    rail20 = data["boundary_rail"]["20"]
    assert rail20["tested"] is True
    assert rail20["changed_in_pair"] is True
    assert rail20["recorded_boundary"] is False
    assert rail20["preferred_run"] == "tag-20"
    assert rail20["preferred_outcome"] == "pass"
    assert any(t["outcome"] == "fail" for t in rail20["tests"])
    assert any(not info["tested"] for info in data["boundary_rail"].values())
    assert data["boundary_rail"]["20"]["tests"]
    assert data["pair"]["changed_offsets"] == [20]
    assert data["pair"]["stable"] is True
    assert data["search"]["trials_run"] == 53
    assert data["search"]["trial_budget"] == 96

    assert sorted(data["artifacts"]) == [
        "fixture.json",
        "report.md",
        "requirements.lock",
        "test_repro.py",
    ]
    assert "def test_tool_call_arguments_parse_as_json_object" in data["artifacts"]["test_repro.py"]
    assert "# Tool-call replay regression" in data["artifacts"]["report.md"]
    assert json.loads(data["artifacts"]["fixture.json"])["parser"] == "qwen3_coder"
    assert any("vllm_legacy" in cmd for cmd in data["replay_commands"])
    assert any("vllm_current" in cmd for cmd in data["replay_commands"])


def test_viewer_escapes_user_controlled_strings(tmp_path) -> None:
    malicious = '</script><img src=x onerror=alert(1)>&"'
    isolate = json.loads(ISOLATE.read_text(encoding="utf-8"))
    isolate["trace"]["source"] = malicious
    baseline = isolate["baseline"]
    baseline["chunks"][0]["text"] = "prefix " + malicious
    baseline["events"][0]["name"] = "read_pdf" + malicious
    baseline["events"][0]["arguments"] = "<b>bad</b>"
    baseline["label"] = "recorded " + malicious
    for trial in isolate["trials"]:
        if trial["schedule_id"] == "recorded":
            trial["chunks"][0]["text"] = "prefix " + malicious
            trial["events"][0]["name"] = "read_pdf" + malicious
            trial["events"][0]["arguments"] = "<b>bad</b>"
            trial["label"] = "recorded " + malicious
            break
    isolate_path = write_json(tmp_path / "malicious-isolate.json", isolate)
    out = tmp_path / "malicious.html"

    proc = run_cli("visualize", "--isolate", isolate_path, "--out", out, "--json")

    assert proc.returncode == 0, proc.stderr
    html = out.read_text(encoding="utf-8")
    assert "</script><img" not in html
    assert "<img " not in html
    assert "onerror=alert(1)>" not in html
    assert "\\u003c/script\\u003e" in html
    assert "innerHTML" not in html
    data = extract_data(html)
    recorded = next(run for run in data["runs"] if run["id"] == "recorded")
    assert recorded["chunks"][0]["text"] == "prefix " + malicious
    assert recorded["events"][0]["name"] == "read_pdf" + malicious
    assert recorded["events"][0]["arguments"] == "<b>bad</b>"
    assert data["trace"]["source"] == malicious


def test_viewer_without_optional_inputs(tmp_path) -> None:
    out = tmp_path / "isolate-only.html"

    proc = run_cli(
        "visualize", "--isolate", ISOLATE, "--out", out, "--json"
    )

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["runs"] == 53
    assert result["artifacts"] == []
    data = extract_data(out.read_text(encoding="utf-8"))
    assert not any(run["id"].startswith("build-") for run in data["runs"])
    assert data["replay_commands"] == [
        "toolcall-replay replay fixtures/qwen3/read_pdf.json "
        "--python <python> --adapter <adapter>"
    ]
    assert "not recorded" not in " ".join(data["source_revisions"])


def test_viewer_human_output(tmp_path) -> None:
    out = tmp_path / "human.html"

    proc = run_cli(*viewer_args(out))

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert "Wrote offline viewer to" in proc.stdout
    assert "Source revisions:" in proc.stdout
    assert "Default comparison: A=recorded vs B=tag-20" in proc.stdout
    assert (
        "Attached artifacts: fixture.json, report.md, requirements.lock, test_repro.py"
        in proc.stdout
    )
    assert "no network requests" in proc.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(proc.stdout)


def test_viewer_error_cases(tmp_path) -> None:
    out = tmp_path / "err.html"

    missing = run_cli(
        "visualize", "--isolate", tmp_path / "nope.json", "--out", out, "--json"
    )
    assert missing.returncode == 2
    assert json.loads(missing.stdout)["error"]["code"] == "VISUALIZE_INPUT_INVALID"
    assert missing.stderr != ""

    wrong = write_json(tmp_path / "wrong.json", {"command": "compare"})
    proc = run_cli(
        "visualize", "--isolate", wrong, "--out", out, "--json"
    )
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "VISUALIZE_INPUT_INVALID"

    bad_compare = write_json(tmp_path / "bad-compare.json", {"command": "isolate"})
    proc = run_cli(
        "visualize",
        "--isolate",
        ISOLATE,
        "--compare",
        bad_compare,
        "--out",
        out,
        "--json",
    )
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "VISUALIZE_INPUT_INVALID"

    empty_export = tmp_path / "empty-export"
    empty_export.mkdir()
    proc = run_cli(
        "visualize",
        "--isolate",
        ISOLATE,
        "--export",
        empty_export,
        "--out",
        out,
        "--json",
    )
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "VISUALIZE_EXPORT_INVALID"

    out_dir = tmp_path / "out-dir"
    out_dir.mkdir()
    proc = run_cli("visualize", "--isolate", ISOLATE, "--out", out_dir, "--json")
    assert proc.returncode == 2
    assert json.loads(proc.stdout)["error"]["code"] == "VIEWER_OUTPUT_ERROR"

    missing_flags = run_cli("visualize", "--json")
    assert missing_flags.returncode == 2
    assert missing_flags.stdout == ""


@pytest.mark.skipif(not CHROME.exists(), reason="Google Chrome not installed")
def test_viewer_renders_offline_in_headless_chrome(tmp_path) -> None:
    out = tmp_path / "chrome.html"
    assert run_cli(*viewer_args(out, "--json")).returncode == 0

    dom_path = tmp_path / "dom.html"
    proc = subprocess.run(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={tmp_path / 'chrome-profile'}",
            "--dump-dom",
            out.as_uri(),
        ],
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    dom = proc.stdout
    for needle in (
        "toolcall-replay viewer",
        "JSON: FAIL",
        "JSON: PASS",
        "SCHEMA: PASS",
        "SCHEMA: SKIPPED",
        "Boundary rail (token offsets)",
        "20 ✓",
        "First emission difference: step",
        "Boundary difference between A and B: added [20], removed []",
        "Accumulated call at step 1",
        "Partial JSON at step 1",
        "Final result (all steps)",
        "Final JSON: INVALID",
        "Copy replay command",
        "Download test_repro.py",
        "Open report.md",
        "changed",
    ):
        assert needle in dom, needle
    assert 'id="run-a"' in dom
    assert "toolcall-replay replay fixtures/qwen3/read_pdf.json" in dom or (
        "toolcall-replay replay" in dom
    )
