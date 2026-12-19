from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from support import READ_PDF, REPO_ROOT, RUNS, load_fixture
from toolcall_replay.assemble import assemble
from toolcall_replay.compare import inspect_trace
from toolcall_replay.runner import (
    build_probe_payload,
    normalize_events,
    run_worker,
)
from toolcall_replay.trace import load_trace, trace_from_dict

TAG_COMMIT = "0decac0d96c42b49572498019f0a0e3600f50398"
IMPORT_COMMAND = (
    "from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser"
)
ADAPTER = REPO_ROOT / "adapters" / "vllm_legacy.py"
SAVED_RUN = RUNS / "vllm-0.22.1" / "read_pdf.json"
SAVED_LOCK = RUNS / "vllm-0.22.1" / "requirements.lock"


def legacy_python() -> Path:
    override = os.environ.get("TOOLCALL_REPLAY_LEGACY_PYTHON")
    path = (
        Path(override).expanduser()
        if override
        else REPO_ROOT / ".venv-legacy" / "bin" / "python"
    )
    if not path.exists():
        pytest.skip(
            f"legacy vLLM environment not found at {path}; "
            "create it with `uv venv --python 3.12 .venv-legacy` and "
            "`VLLM_TARGET_DEVICE=empty uv pip install --python .venv-legacy/bin/python "
            "-r runs/vllm-0.22.1/requirements.lock`"
        )
    return path


def recorded_events(trace) -> list[dict]:
    return normalize_events(
        [event.model_dump(exclude_none=True) for event in (trace.observed or [])]
    )


def test_recorded_ids_normalize_the_same_as_fresh_replay_events() -> None:
    data = load_fixture()
    data["observed"][0]["id"] = "call_recorded"
    data["observed"][0]["type"] = "function"
    trace = trace_from_dict(data)
    replayed = [
        {"step": 2, "index": 0, "id": "call_fresh", "name": "read_pdf", "arguments": ""},
        {"step": 3, "index": 0, "arguments": "{"},
        {"step": 4, "index": 0, "arguments": '"page": 1'},
    ]

    assert normalize_events(replayed) == recorded_events(trace)


def test_probe_payload_contains_only_input_fields() -> None:
    trace = load_trace(READ_PDF)

    payload = build_probe_payload(trace)

    assert set(payload) == {"schema_version", "engine", "tokenizer", "request", "chunks"}
    encoded = json.dumps(payload)
    assert '"observed"' not in encoded
    assert '"expected"' not in encoded
    assert "observed" not in payload
    assert "expected" not in payload
    assert payload["schema_version"] == 1
    assert payload["engine"] == {"parser": "qwen3_coder"}
    assert payload["tokenizer"] == {
        "kind": "stub",
        "vocab": {"<tool_call>": 248058, "</tool_call>": 248059},
    }
    assert payload["request"]["tools"][0]["function"]["name"] == "read_pdf"
    assert payload["request"]["messages"] == []
    assert payload["request"]["tool_choice"] == "auto"
    assert [c["text"] for c in payload["chunks"]] == [
        c.text for c in trace.chunks
    ]
    assert [c["ids"] for c in payload["chunks"]] == [c.ids for c in trace.chunks]


def test_legacy_parser_emits_recorded_fragments_twice_in_fresh_instances() -> None:
    python = legacy_python()
    trace = load_trace(READ_PDF)
    payload = build_probe_payload(trace)

    first = run_worker(payload, python=python, adapter=ADAPTER, timeout=300)
    second = run_worker(payload, python=python, adapter=ADAPTER, timeout=300)

    for result in (first, second):
        assert result["ok"] is True
        assert result["adapter"] == "vllm_legacy"
        assert result["interface"] == "extract_tool_calls_streaming"
        assert result["parser"] == "qwen3_coder"
        assert result["finish_status"] == "completed"
        assert result["error"] is None

        fingerprint = result["fingerprint"]
        assert fingerprint["vllm_version"] == "0.22.1"
        assert fingerprint["vllm_distribution_version"].startswith("0.22.1")
        assert fingerprint["vllm_commit"] == TAG_COMMIT
        assert fingerprint["vllm_worktree_dirty"] in (False, None)
        assert fingerprint["python"].startswith("3.12")
        assert fingerprint["import_command"] == IMPORT_COMMAND
        assert fingerprint["parser_class"] == (
            "vllm.tool_parsers.qwen3coder_tool_parser.Qwen3CoderToolParser"
        )
        assert fingerprint["platform"]
        assert {"step": 1, "text": "\n\n"} in result["content_events"]
        assert {"step": 5, "text": ""} in result["content_events"]

    recorded = recorded_events(trace)
    assert normalize_events(first["events"]) == recorded
    assert normalize_events(second["events"]) == recorded
    assert [event["step"] for event in first["events"]] == [2, 3, 4]
    assert any("id" in event for event in first["events"])


def test_replayed_legacy_run_reproduces_the_malformed_arguments() -> None:
    python = legacy_python()
    trace = load_trace(READ_PDF)
    payload = build_probe_payload(trace)

    run = run_worker(payload, python=python, adapter=ADAPTER, timeout=300)

    calls = assemble(run["events"])
    assert len(calls) == 1
    assert calls[0].name == "read_pdf"
    assert calls[0].arguments == '{"page": 1'

    assert run["finish_status"] == "completed"
    result = inspect_trace(
        trace,
        events=run["events"],
        evidence="replayed",
        finish_status=run["finish_status"],
    )
    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert result["evidence"] == "replayed"
    assert result["trace"]["complete"] is True
    assert result["checks"]["completion"]["status"] == "pass"
    assert "finish_status='completed'" in result["checks"]["completion"]["detail"]
    assert [f["code"] for f in result["findings"]] == ["INVALID_ARGUMENT_JSON"]
    assert result["calls"][0]["name"] == "read_pdf"
    assert result["calls"][0]["arguments"] == '{"page": 1'
    assert result["checks"]["json"]["status"] == "fail"
    assert result["checks"]["schema"]["status"] == "skipped"

    recorded = inspect_trace(trace)
    assert result["calls"][0]["arguments"] == recorded["calls"][0]["arguments"]
    assert result["calls"][0]["name"] == recorded["calls"][0]["name"]
    assert [f["code"] for f in result["findings"]] == [
        f["code"] for f in recorded["findings"]
    ]


def test_saved_failing_run_artifact_matches_verified_revision() -> None:
    assert SAVED_RUN.exists(), f"missing saved run artifact {SAVED_RUN}"
    saved = json.loads(SAVED_RUN.read_text(encoding="utf-8"))
    trace = load_trace(READ_PDF)

    assert saved["schema_version"] == 1
    assert saved["kind"] == "probe_run"
    assert saved["evidence"] == "replayed"
    assert saved["trace"]["path"] == "fixtures/qwen3/read_pdf.json"
    assert saved["trace"]["sha256"] == hashlib.sha256(READ_PDF.read_bytes()).hexdigest()
    assert len(saved["runs"]) == 2
    assert any("requirements.lock" in command for command in saved["setup_commands"])
    assert not any("-e " in command for command in saved["setup_commands"])
    assert all("/Users/" not in command for command in saved["setup_commands"])
    for run in saved["runs"]:
        assert run["finish_status"] == "completed"

    recorded = recorded_events(trace)
    for run in saved["runs"]:
        assert normalize_events(run["events"]) == recorded
        fingerprint = run["fingerprint"]
        assert fingerprint["vllm_version"] == "0.22.1"
        assert fingerprint["vllm_distribution_version"].startswith("0.22.1")
        assert fingerprint["vllm_commit"] == TAG_COMMIT
        assert fingerprint["python"].startswith("3.12")
        assert fingerprint["import_command"] == IMPORT_COMMAND
        assert fingerprint["platform"]
        assert "/Users/" not in json.dumps(fingerprint)
        assert {"step": 5, "text": ""} in run["content_events"]

    comparison = saved["comparison"]
    assert comparison["fresh_runs_match"] is True
    assert comparison["recorded_observation_match"] is True
    assert comparison["assembled_arguments"] == '{"page": 1'
    assert comparison["findings"] == ["INVALID_ARGUMENT_JSON"]

    raw_saved = SAVED_RUN.read_text(encoding="utf-8")
    assert "/Users/" not in raw_saved
    assert "/private/" not in raw_saved

    assert SAVED_LOCK.exists(), f"missing dependency lock {SAVED_LOCK}"
    lock = SAVED_LOCK.read_text(encoding="utf-8")
    assert "vllm" in lock
    assert "pydantic==" in lock
    assert "jsonschema==" in lock or "jsonschema" in lock
    assert "/Users/" not in lock
