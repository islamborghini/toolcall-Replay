from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from support import REPO_ROOT, run_cli, subprocess_env, write_json
from toolcall_replay.trace import load_trace

CAPTURE_ADAPTER = REPO_ROOT / "adapters" / "capture.py"
CURRENT_ADAPTER = REPO_ROOT / "adapters" / "vllm_current.py"
CURRENT_COMMIT = "a8f6a7ada58c7e1a999d4b01c9dfe496b40ae708"


def current_python() -> Path:
    override = os.environ.get("TOOLCALL_REPLAY_CURRENT_PYTHON")
    path = (
        Path(override).expanduser()
        if override
        else REPO_ROOT / ".venv-current" / "bin" / "python"
    )
    if not path.exists():
        pytest.skip(
            f"current vLLM environment not found at {path}; install the current "
            "checkout with VLLM_TARGET_DEVICE=empty"
        )
    return path


def run_capture_cli(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(current_python()), str(CAPTURE_ADAPTER), *(str(a) for a in args)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )


def offline_env() -> dict[str, str]:
    env = subprocess_env()
    closed = "http://127.0.0.1:9"
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env[key] = closed
    env["NO_PROXY"] = ""
    return env


def replay_offline(trace_path: Path) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "toolcall_replay",
            "replay",
            str(trace_path),
            "--python",
            str(current_python()),
            "--adapter",
            str(CURRENT_ADAPTER),
            "--json",
        ],
        cwd=REPO_ROOT,
        env=offline_env(),
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    return json.loads(proc.stdout)


def test_record_once_and_replay_captured_parser_result_offline(tmp_path) -> None:
    capture_path = tmp_path / "captured.json"
    proc = run_capture_cli(
        "--out", capture_path, "--case", "read_pdf", "--trace-id", "demo-capture"
    )

    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["out"] == str(capture_path)
    assert summary["trace_id"] == "demo-capture"
    assert summary["pin_ok"] is True
    assert summary["pinned_commit"] == CURRENT_COMMIT
    assert summary["completion_status"] == "completed"
    assert summary["policy_filtered"] is False
    assert summary["event_count"] == 5
    assert summary["none_events"] == 2
    assert summary["parser_calls"][0]["name"] == "read_pdf"
    assert summary["parser_calls"][0]["arguments"] == '{"page": 1}'
    assert summary["parser_calls"][0]["value"] == {"page": 1}
    assert summary["client_calls"] == summary["parser_calls"]

    trace = load_trace(capture_path)
    assert trace.kind == "recorded"
    assert trace.is_complete is True
    assert trace.capture is not None
    meta = trace.capture
    assert meta["trace_id"] == "demo-capture"
    assert meta["choice_index"] == 0
    assert meta["mode"] == "chat_stream_processor_harness"
    assert meta["completion_status"] == "completed"
    assert meta["finish_reason"] == "tool_calls"
    assert meta["overflow"] is False
    assert meta["model"] == "synthetic-model"
    assert meta["tokenizer"]["revision"] == "stub-v1"
    assert meta["parser_settings"]["tool_parser"] == "qwen3_coder"
    assert meta["tool_schemas"] == trace.request.model_dump(mode="json", exclude_none=True)["tools"]
    assert meta["prompt_state"]["available"] is True
    assert meta["prompt_state"]["prompt_token_ids"] == []
    assert "prompt" in meta["prompt_state"]["limitation"]
    assert meta["vllm"]["vllm_commit"] == CURRENT_COMMIT
    assert meta["vllm"]["pin_ok"] is True
    assert meta["hook"]["name"] == "toolcall-replay-capture"
    assert meta["hook"]["pinned_commit"] == CURRENT_COMMIT
    assert meta["final"]["parser_calls"] == meta["final"]["client_calls"]
    assert meta["filtering"]["policy_filtered"] is False
    assert len(meta["events"]) == 5
    assert all("parse_delta_input" in event for event in meta["events"])
    assert all("parse_delta_output" in event for event in meta["events"])
    assert all("step_output" in event for event in meta["events"])
    assert meta["events"][0]["parse_delta_output"] is None
    assert meta["events"][0]["step_output"]["delta"] is None
    assert meta["events"][1]["parse_delta_input"]["delta_text"].startswith("\n<function=")
    assert meta["events"][-1]["step_output"]["finish_reason"] == "tool_calls"

    inspected = run_cli("inspect", capture_path, "--json")
    assert inspected.returncode == 0, inspected.stderr
    inspect_result = json.loads(inspected.stdout)
    assert inspect_result["evidence"] == "recorded"
    assert inspect_result["status"] == "pass"
    assert inspect_result["calls"][0]["arguments"] == '{"page": 1}'
    assert inspect_result["calls"][0]["json"]["value"] == {"page": 1}

    replayed = replay_offline(capture_path)
    assert replayed["command"] == "replay"
    assert replayed["status"] == "pass"
    assert replayed["exit_code"] == 0
    assert replayed["evidence"] == "replayed"
    assert replayed["findings"] == []
    assert replayed["replay"]["finish_status"] == "completed"
    assert replayed["replay"]["recorded_observation_match"] is True
    assert replayed["replay"]["fingerprint"]["vllm_commit"] == CURRENT_COMMIT
    assert replayed["calls"][0]["name"] == meta["final"]["parser_calls"][0]["name"]
    assert replayed["calls"][0]["arguments"] == meta["final"]["parser_calls"][0]["arguments"]
    assert replayed["calls"][0]["json"]["value"] == meta["final"]["parser_calls"][0]["value"]


def test_concurrent_requests_keep_events_separate_and_replay_offline(tmp_path) -> None:
    out_dir = tmp_path / "concurrent"
    proc = run_capture_cli("--concurrent-out", out_dir)

    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["pin_ok"] is True
    assert summary["isolation_ok"] is True
    assert summary["crossed_events"] is False
    captures = {item["trace_id"]: item for item in summary["captures"]}
    assert set(captures) == {"req-read-pdf", "req-read-note"}
    assert captures["req-read-pdf"]["tool_names"] == ["read_pdf"]
    assert captures["req-read-note"]["tool_names"] == ["read_note"]
    assert all(not item["foreign_tool_names"] for item in captures.values())
    assert captures["req-read-pdf"]["parser_calls"][0]["value"] == {"page": 1}
    assert captures["req-read-note"]["parser_calls"][0]["value"] == {"note_id": 7}

    documents = {}
    for trace_id, expected_tool, expected_value in (
        ("req-read-pdf", "read_pdf", {"page": 1}),
        ("req-read-note", "read_note", {"note_id": 7}),
    ):
        path = Path(captures[trace_id]["path"])
        assert path.exists()
        document = json.loads(path.read_text(encoding="utf-8"))
        documents[trace_id] = document
        meta = document["capture"]
        assert meta["trace_id"] == trace_id
        assert meta["completion_status"] == "completed"
        assert [call["name"] for call in meta["final"]["parser_calls"]] == [expected_tool]
        assert meta["final"]["parser_calls"][0]["value"] == expected_value
        names = {
            event["name"]
            for event in document["observed"]
            if "name" in event
        }
        assert names == {expected_tool}
        texts = [chunk["text"] for chunk in document["chunks"]]
        assert any(expected_tool in text for text in texts)
        other_tool = "read_note" if expected_tool == "read_pdf" else "read_pdf"
        assert not any(other_tool in text for text in texts)

    pdf_replay = replay_offline(Path(captures["req-read-pdf"]["path"]))
    note_replay = replay_offline(Path(captures["req-read-note"]["path"]))
    assert pdf_replay["status"] == "pass"
    assert pdf_replay["calls"][0]["name"] == "read_pdf"
    assert pdf_replay["calls"][0]["json"]["value"] == {"page": 1}
    assert pdf_replay["replay"]["recorded_observation_match"] is True
    assert note_replay["status"] == "pass"
    assert note_replay["calls"][0]["name"] == "read_note"
    assert note_replay["calls"][0]["json"]["value"] == {"note_id": 7}
    assert note_replay["replay"]["recorded_observation_match"] is True


def test_server_hook_probe_and_failure_isolation(tmp_path) -> None:
    out_dir = tmp_path / "hook"
    proc = run_capture_cli("--hook-probe-out", out_dir)

    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["pin_ok"] is True
    assert summary["hook_installed"] is True
    assert len(summary["captured_files"]) == 2
    assert summary["tools_signature"] == [["read_note"], ["read_pdf"]]
    assert summary["server_hook_modes"] == ["server_hook"]
    assert summary["completion_statuses"] == ["completed"]
    assert summary["post_uninstall_added_files"] == 0
    assert summary["capture_failure_hook_installed"] is True
    assert summary["capture_failure_preserved_response"] is True
    assert summary["capture_failure_recorded"] is True
    assert summary["capture_failure_errors"]
    assert "FileExistsError" in summary["capture_failure_errors"][0]

    for name in summary["captured_files"]:
        trace = load_trace(out_dir / name)
        assert trace.capture is not None
        assert trace.capture["mode"] == "server_hook"
        assert trace.capture["completion_status"] == "completed"
        assert trace.capture["vllm"]["vllm_commit"] == CURRENT_COMMIT
        assert trace.capture["vllm"]["pin_ok"] is True


def test_capture_overhead_is_measured(tmp_path) -> None:
    overhead_path = tmp_path / "overhead.json"
    proc = run_capture_cli(
        "--benchmark-out", overhead_path, "--iterations", "10", "--case", "read_pdf"
    )

    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    saved = json.loads(overhead_path.read_text(encoding="utf-8"))
    assert saved == summary
    assert saved["schema_version"] == 1
    assert saved["case"] == "read_pdf"
    assert saved["iterations"] == 10
    assert saved["chunks_per_run"] == 5
    assert saved["with_capture"]["total_seconds"] > 0
    assert saved["without_capture"]["total_seconds"] > 0
    assert saved["with_capture"]["per_run_ms"] > 0
    assert saved["without_capture"]["per_run_ms"] > 0
    assert saved["with_capture"]["per_chunk_ms"] > 0
    assert saved["overhead_ms_per_run"] == pytest.approx(
        saved["with_capture"]["per_run_ms"] - saved["without_capture"]["per_run_ms"],
        abs=0.01,
    )
    assert saved["overhead_percent"] >= 0
    assert saved["captured_files"] == 10
    assert saved["captured_bytes"] > 0
    assert saved["captured_bytes_per_run"] > 0
    assert "excludes model inference" in saved["scope"]
    assert "opt-in" in saved["recommendation"]
    assert "measured overhead" in saved["recommendation"]
    assert saved["vllm"]["vllm_commit"] == CURRENT_COMMIT
    assert saved["vllm"]["pin_ok"] is True
    raw = overhead_path.read_text(encoding="utf-8")
    for marker in ("/Users/", "/private/", "/tmp/"):
        assert marker not in raw


def test_saved_capture_and_overhead_artifacts_match_pinned_checkout() -> None:
    capture_path = REPO_ROOT / "runs" / "capture" / "read_pdf.json"
    trace = load_trace(capture_path)
    meta = trace.capture
    assert meta is not None
    assert meta["trace_id"] == "capture-read-pdf"
    assert meta["mode"] == "chat_stream_processor_harness"
    assert meta["completion_status"] == "completed"
    assert meta["vllm"]["vllm_commit"] == CURRENT_COMMIT
    assert meta["vllm"]["pin_ok"] is True
    assert meta["final"]["parser_calls"][0]["name"] == "read_pdf"
    assert meta["final"]["parser_calls"][0]["arguments"] == '{"page": 1}'
    assert meta["final"]["parser_calls"][0]["value"] == {"page": 1}
    raw = capture_path.read_text(encoding="utf-8")
    for marker in ("/Users/", "/private/", "/tmp/"):
        assert marker not in raw

    overhead = json.loads(
        (REPO_ROOT / "runs" / "capture" / "overhead.json").read_text(encoding="utf-8")
    )
    assert overhead["iterations"] == 50
    assert overhead["captured_files"] == 50
    assert overhead["with_capture"]["per_run_ms"] > 0
    assert overhead["without_capture"]["per_run_ms"] > 0
    assert overhead["vllm"]["vllm_commit"] == CURRENT_COMMIT
    assert overhead["vllm"]["pin_ok"] is True

    for name, expected_tool, expected_value in (
        ("req-read-pdf.json", "read_pdf", {"page": 1}),
        ("req-read-note.json", "read_note", {"note_id": 7}),
    ):
        path = REPO_ROOT / "runs" / "capture" / "concurrent" / name
        concurrent_trace = load_trace(path)
        assert concurrent_trace.capture is not None
        assert concurrent_trace.capture["mode"] == "concurrent_isolation_probe"
        assert concurrent_trace.capture["completion_status"] == "completed"
        assert [call["name"] for call in concurrent_trace.capture["final"]["parser_calls"]] == [expected_tool]
        assert concurrent_trace.capture["final"]["parser_calls"][0]["value"] == expected_value
        text = path.read_text(encoding="utf-8")
        for marker in ("/Users/", "/private/", "/tmp/"):
            assert marker not in text
