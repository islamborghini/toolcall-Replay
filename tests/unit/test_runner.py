from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from support import READ_PDF, load_fixture, make_trace_dict
from toolcall_replay.runner import (
    WorkerError,
    build_probe_payload,
    normalize_events,
    run_worker,
)
from toolcall_replay.trace import trace_from_dict


def run_fake_worker(tmp_path: Path, body: str, payload: dict | None = None, timeout: float = 10.0):
    adapter = tmp_path / "fake_adapter.py"
    adapter.write_text(body, encoding="utf-8")
    return run_worker(payload or {}, python=sys.executable, adapter=adapter, timeout=timeout)


def emit(result: dict, exit_code: int = 0) -> str:
    return (
        "import json, sys\n"
        f"print(json.dumps({result!r}))\n"
        f"raise SystemExit({exit_code})\n"
    )


def test_normalize_events_strips_only_transient_metadata() -> None:
    events = [
        {
            "step": 2,
            "index": 0,
            "id": "call_a",
            "type": "function",
            "name": "read_pdf",
            "arguments": "",
        },
        {"step": 3, "index": 0, "arguments": "{"},
    ]

    assert normalize_events(events) == [
        {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""},
        {"step": 3, "index": 0, "arguments": "{"},
    ]


def test_build_probe_payload_includes_resolved_request_defaults() -> None:
    data = load_fixture(READ_PDF)
    del data["request"]["messages"]
    trace = trace_from_dict(data)

    payload = build_probe_payload(trace)

    request = payload["request"]
    assert request["messages"] == []
    assert request["tool_choice"] == "auto"
    assert request["model"] == "dummy"
    assert request["tools"][0]["type"] == "function"
    encoded = json.dumps(payload)
    assert '"observed"' not in encoded
    assert '"expected"' not in encoded


def test_valid_worker_result_is_returned_with_events_retained(tmp_path) -> None:
    result = {
        "ok": True,
        "finish_status": "completed",
        "events": [
            {"step": 2, "index": 0, "id": "call_x", "name": "read_pdf", "arguments": ""},
            {"step": 3, "index": 0, "arguments": "{"},
        ],
    }

    out = run_fake_worker(tmp_path, emit(result))

    assert out["ok"] is True
    assert out["finish_status"] == "completed"
    assert out["events"][0]["id"] == "call_x"
    assert out["events"][1] == {"step": 3, "index": 0, "arguments": "{"}


def test_worker_parser_exception_is_reported_separately(tmp_path) -> None:
    result = {
        "ok": False,
        "finish_status": "error",
        "events": [],
        "error": {
            "type": "ValueError",
            "message": "parser boom",
            "stage": "extract_tool_calls_streaming",
            "step": 4,
        },
    }

    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit(result))

    assert excinfo.value.code == "PARSER_EXCEPTION"
    assert "parser boom" in excinfo.value.message
    assert excinfo.value.result["error"]["stage"] == "extract_tool_calls_streaming"


def test_worker_setup_failure_is_an_adapter_error(tmp_path) -> None:
    result = {
        "ok": False,
        "finish_status": "error",
        "events": [],
        "error": {"type": "ValidationError", "message": "bad request", "stage": "setup"},
    }

    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit(result))

    assert excinfo.value.code == "ADAPTER_ERROR"
    assert "bad request" in excinfo.value.message


def test_worker_nonzero_exit_preserves_structured_error(tmp_path) -> None:
    result = {
        "ok": False,
        "finish_status": "error",
        "events": [],
        "error": {"type": "InvalidInput", "message": "stdin is bad", "stage": "input"},
    }

    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit(result, exit_code=2))

    assert excinfo.value.code == "ADAPTER_ERROR"
    assert excinfo.value.returncode == 2
    assert "InvalidInput: stdin is bad" in excinfo.value.message
    assert excinfo.value.result == result


def test_worker_stdout_garbage_is_a_protocol_error(tmp_path) -> None:
    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, 'print("not json")\n')

    assert excinfo.value.code == "ADAPTER_PROTOCOL_ERROR"


def test_worker_empty_output_is_a_protocol_error(tmp_path) -> None:
    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, "pass\n")

    assert excinfo.value.code == "ADAPTER_PROTOCOL_ERROR"


def test_worker_missing_events_list_is_a_protocol_error(tmp_path) -> None:
    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit({"ok": True}))

    assert excinfo.value.code == "ADAPTER_PROTOCOL_ERROR"


@pytest.mark.parametrize(
    "bad_event",
    [
        {"step": "1", "index": 0},
        {"step": 0, "index": 0},
        {"step": 1, "index": -1},
        {"step": 1, "index": 0, "arguments": {"not": "a string"}},
        {"step": 1, "index": 0, "arguments": 5},
        {"step": 1, "index": 0, "unexpected": 1},
    ],
)
def test_worker_invalid_events_are_rejected(tmp_path, bad_event) -> None:
    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit({"ok": True, "events": [bad_event]}))

    assert excinfo.value.code == "ADAPTER_PROTOCOL_ERROR"
    assert "event 0" in excinfo.value.message


def test_worker_timeout_is_reported(tmp_path) -> None:
    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, "import time\ntime.sleep(5)\n", timeout=0.2)

    assert excinfo.value.code == "ADAPTER_TIMEOUT"


def test_worker_unavailable_paths_are_reported(tmp_path) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text("pass\n", encoding="utf-8")

    with pytest.raises(WorkerError) as excinfo:
        run_worker({}, python=tmp_path / "missing-python", adapter=adapter)
    assert excinfo.value.code == "ADAPTER_UNAVAILABLE"

    with pytest.raises(WorkerError) as excinfo:
        run_worker({}, python=sys.executable, adapter=tmp_path / "missing.py")
    assert excinfo.value.code == "ADAPTER_UNAVAILABLE"


def test_probe_payload_for_trace_without_parser_fields_is_still_input_only() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [{"step": 1, "index": 0, "name": "read_pdf", "arguments": "{}"}],
            expected=None,
        )
    )

    payload = build_probe_payload(trace)

    assert set(payload) == {"schema_version", "engine", "tokenizer", "request", "chunks"}
    assert payload["schema_version"] == 1
