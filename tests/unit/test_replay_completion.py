from __future__ import annotations

import sys
from pathlib import Path

import pytest

from support import READ_PDF, load_fixture, make_trace_dict
from toolcall_replay.compare import inspect_trace
from toolcall_replay.runner import WorkerError, run_worker
from toolcall_replay.trace import trace_from_dict

DEFAULT_OBSERVED = [
    {"step": 2, "index": 0, "name": "read_pdf"},
    {"step": 3, "index": 0, "arguments": '{"page": 1}'},
]
INCOMPLETE_CHUNKS = [
    {"text": f"step-{i}", "ids": [i]} for i in range(1, 6)
]


def complete_trace():
    return trace_from_dict(make_trace_dict(DEFAULT_OBSERVED))


def incomplete_trace():
    return trace_from_dict(
        make_trace_dict(DEFAULT_OBSERVED, chunks=INCOMPLETE_CHUNKS)
    )


def events_of(trace) -> list[dict]:
    return [event.model_dump(exclude_none=True) for event in trace.observed or []]


def run_fake_worker(
    tmp_path: Path,
    body: str,
    payload: dict | None = None,
    timeout: float = 10.0,
):
    adapter = tmp_path / "fake_adapter.py"
    adapter.write_text(body, encoding="utf-8")
    return run_worker(
        payload or {}, python=sys.executable, adapter=adapter, timeout=timeout
    )


def emit(result: dict, exit_code: int = 0) -> str:
    return (
        "import json, sys\n"
        f"print(json.dumps({result!r}))\n"
        f"raise SystemExit({exit_code})\n"
    )


# --- compare: recorded path ---


@pytest.mark.parametrize("finish_status", [None, "completed", "incomplete", "error", "other"])
def test_recorded_complete_trace_ignores_finish_status(finish_status):
    trace = trace_from_dict(load_fixture(READ_PDF))

    result = inspect_trace(trace, finish_status=finish_status)

    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert result["evidence"] == "recorded"
    assert result["error"] is None
    assert result["trace"]["complete"] is True
    assert result["checks"]["completion"]["status"] == "pass"
    assert "finish_status" not in result["checks"]["completion"]["detail"]
    assert [f["code"] for f in result["findings"]] == ["INVALID_ARGUMENT_JSON"]


def test_recorded_complete_passing_trace_evaluates_normally_with_incomplete_status():
    trace = complete_trace()

    result = inspect_trace(trace, finish_status="incomplete")

    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["evidence"] == "synthetic"
    assert result["error"] is None
    assert result["trace"]["complete"] is True
    assert result["checks"]["completion"]["status"] == "pass"
    assert "finish_status" not in result["checks"]["completion"]["detail"]
    assert result["findings"] == []


@pytest.mark.parametrize("finish_status", [None, "completed", "incomplete"])
def test_recorded_incomplete_trace_details_have_no_finish_status(finish_status):
    data = load_fixture(READ_PDF)
    del data["chunks"][-1]["finished"]
    trace = trace_from_dict(data)

    result = inspect_trace(trace, path="incomplete.json", finish_status=finish_status)

    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["error"]["details"] == {
        "reason": "missing_finish_event",
        "steps": 5,
    }
    assert "finish_status" not in result["error"]["details"]
    assert result["checks"]["completion"]["status"] == "fail"
    assert result["findings"] == []
    assert result["trace"]["complete"] is False
    call = result["calls"][0]
    assert call["checks"] == {
        "name": "skipped",
        "json": "skipped",
        "schema": "skipped",
        "expected_values": "skipped",
    }
    assert call["schema"]["reason"] == "incomplete capture"
    assert call["expected_values"]["reason"] == "incomplete capture"


# --- compare: replay path ---


def test_replay_complete_trace_with_completed_finish_status_evaluates():
    trace = complete_trace()

    result = inspect_trace(
        trace, events=events_of(trace), finish_status="completed"
    )

    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["evidence"] == "replayed"
    assert result["error"] is None
    assert result["trace"]["complete"] is True
    assert result["checks"]["completion"]["status"] == "pass"
    assert "replay finish_status='completed'" in result["checks"]["completion"]["detail"]
    assert result["findings"] == []
    assert result["calls"][0]["checks"] == {
        "name": "pass",
        "json": "pass",
        "schema": "pass",
        "expected_values": "pass",
    }


@pytest.mark.parametrize("kwargs", [{}, {"finish_status": None}])
def test_replay_complete_trace_missing_finish_status_is_incomplete(kwargs):
    trace = complete_trace()

    result = inspect_trace(trace, events=events_of(trace), **kwargs)

    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["evidence"] == "replayed"
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["error"]["details"] == {
        "reason": "finish_status_missing",
        "steps": 5,
        "finish_status": None,
    }
    assert "finish_status" in result["error"]["message"]
    assert result["checks"]["completion"]["status"] == "fail"
    assert result["findings"] == []
    assert result["calls"]
    assert all(
        status == "skipped"
        for call in result["calls"]
        for status in call["checks"].values()
    )
    assert result["trace"]["complete"] is False


@pytest.mark.parametrize("finish_status", ["incomplete", "error", "bogus", ""])
def test_replay_complete_trace_non_completed_finish_status_is_incomplete(finish_status):
    trace = complete_trace()

    result = inspect_trace(
        trace, events=events_of(trace), finish_status=finish_status
    )

    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["evidence"] == "replayed"
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["error"]["details"] == {
        "reason": "finish_status_not_completed",
        "steps": 5,
        "finish_status": finish_status,
    }
    assert "finish_status" in result["error"]["message"]
    assert result["checks"]["completion"]["status"] == "fail"
    assert result["findings"] == []
    assert result["calls"]
    assert result["trace"]["complete"] is False


def test_replay_incomplete_trace_with_completed_finish_status_is_incomplete():
    trace = incomplete_trace()

    result = inspect_trace(
        trace, events=events_of(trace), finish_status="completed"
    )

    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["evidence"] == "replayed"
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["error"]["details"] == {
        "reason": "missing_finish_event",
        "steps": 5,
        "finish_status": "completed",
    }
    assert result["checks"]["completion"]["status"] == "fail"
    assert result["findings"] == []
    assert result["trace"]["complete"] is False


@pytest.mark.parametrize(
    "finish_status",
    [None, "incomplete", "error", "bogus"],
)
def test_replay_missing_finish_event_takes_precedence_over_finish_status(
    finish_status,
):
    trace = incomplete_trace()

    result = inspect_trace(
        trace, events=events_of(trace), finish_status=finish_status
    )

    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["error"]["details"] == {
        "reason": "missing_finish_event",
        "steps": 5,
        "finish_status": finish_status,
    }
    assert result["trace"]["complete"] is False


@pytest.mark.parametrize("kwargs", [{"events": []}, {"calls": []}])
def test_empty_replay_inputs_still_require_finish_status(kwargs):
    trace = trace_from_dict(make_trace_dict([], expected=[]))

    missing = inspect_trace(trace, **kwargs)

    assert missing["status"] == "incomplete"
    assert missing["exit_code"] == 2
    assert missing["evidence"] == "replayed"
    assert missing["error"]["code"] == "INCOMPLETE_TRACE"
    assert missing["error"]["details"] == {
        "reason": "finish_status_missing",
        "steps": 5,
        "finish_status": None,
    }
    assert missing["trace"]["complete"] is False

    completed = inspect_trace(trace, finish_status="completed", **kwargs)

    assert completed["status"] == "pass"
    assert completed["exit_code"] == 0
    assert completed["evidence"] == "replayed"
    assert completed["checks"]["completion"]["status"] == "pass"
    assert "replay finish_status='completed'" in completed["checks"]["completion"]["detail"]
    assert completed["trace"]["complete"] is True


def test_replay_evidence_recorded_does_not_bypass_finish_status_gating():
    trace = complete_trace()
    events = events_of(trace)

    missing = inspect_trace(trace, events=events, evidence="recorded")

    assert missing["status"] == "incomplete"
    assert missing["exit_code"] == 2
    assert missing["evidence"] == "recorded"
    assert missing["error"]["code"] == "INCOMPLETE_TRACE"
    assert missing["error"]["details"] == {
        "reason": "finish_status_missing",
        "steps": 5,
        "finish_status": None,
    }
    assert missing["trace"]["complete"] is False

    completed = inspect_trace(
        trace, events=events, evidence="recorded", finish_status="completed"
    )

    assert completed["status"] == "pass"
    assert completed["evidence"] == "recorded"
    assert completed["checks"]["completion"]["status"] == "pass"


def test_incomplete_replay_call_shells_report_incomplete_capture_reasons():
    trace = complete_trace()

    result = inspect_trace(trace, events=events_of(trace))

    call = result["calls"][0]
    assert call["checks"] == {
        "name": "skipped",
        "json": "skipped",
        "schema": "skipped",
        "expected_values": "skipped",
    }
    assert call["json"]["reason"] == "incomplete"
    assert call["schema"]["status"] == "skipped"
    assert call["schema"]["errors"] == []
    assert call["schema"]["reason"] == "incomplete capture"
    assert call["expected_values"]["status"] == "skipped"
    assert call["expected_values"]["diffs"] == []
    assert call["expected_values"]["reason"] == "incomplete capture"
    for name in ("tool_count", "names", "json", "schema", "expected_values"):
        assert result["checks"][name]["status"] == "skipped"
        assert result["checks"][name]["detail"] == "incomplete capture"
    assert result["checks"]["completion"]["status"] == "fail"


# --- runner protocol validation ---


@pytest.mark.parametrize("finish_status", ["completed", "incomplete"])
def test_ok_worker_accepts_valid_finish_status(tmp_path, finish_status):
    result = {
        "ok": True,
        "finish_status": finish_status,
        "events": [
            {"step": 2, "index": 0, "id": "call_x", "name": "read_pdf", "arguments": ""}
        ],
    }

    out = run_fake_worker(tmp_path, emit(result))

    assert out["ok"] is True
    assert out["finish_status"] == finish_status
    assert out["events"][0]["id"] == "call_x"


@pytest.mark.parametrize(
    "finish_status",
    [None, True, 1, [], {}, "error", "unknown", ""],
)
def test_ok_worker_rejects_invalid_finish_status(tmp_path, finish_status):
    result = {"ok": True, "finish_status": finish_status, "events": []}

    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit(result))

    error = excinfo.value
    assert error.code == "ADAPTER_PROTOCOL_ERROR"
    assert "finish_status" in error.message
    assert error.result == result


def test_ok_worker_rejects_missing_finish_status(tmp_path):
    result = {"ok": True, "events": []}

    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit(result))

    error = excinfo.value
    assert error.code == "ADAPTER_PROTOCOL_ERROR"
    assert "finish_status" in error.message
    assert error.result == result


def test_invalid_event_is_reported_before_missing_finish_status(tmp_path):
    result = {"ok": True, "events": [{"step": "1", "index": 0}]}

    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit(result))

    error = excinfo.value
    assert error.code == "ADAPTER_PROTOCOL_ERROR"
    assert "event 0" in error.message
    assert "finish_status" not in error.message


@pytest.mark.parametrize(
    ("stage", "expected_code"),
    [
        ("extract_tool_calls_streaming", "PARSER_EXCEPTION"),
        ("setup", "ADAPTER_ERROR"),
        ("other", "ADAPTER_ERROR"),
    ],
)
def test_ok_false_does_not_require_finish_status(tmp_path, stage, expected_code):
    result = {
        "ok": False,
        "events": [],
        "error": {"type": "ValueError", "message": "boom", "stage": stage},
    }

    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit(result))

    error = excinfo.value
    assert error.code == expected_code
    assert "boom" in error.message
    assert error.result == result


@pytest.mark.parametrize(
    "stdout",
    [
        '{"ok": true, "finish_status": "completed", "events": [], "fingerprint": {"x": NaN}}',
        '{"ok": true, "finish_status": "completed", "events": [], "fingerprint": {"x": Infinity}}',
        '{"ok": true, "finish_status": "completed", "events": [], "fingerprint": {"x": -Infinity}}',
        '{"ok": true, "finish_status": "completed", "events": [], "fingerprint": {"x": 1e400}}',
    ],
)
def test_worker_non_finite_stdout_is_protocol_error(tmp_path, stdout):
    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, f"print({stdout!r})\n")

    assert excinfo.value.code == "ADAPTER_PROTOCOL_ERROR"


@pytest.mark.parametrize("content_events", [None, "text", {}, 5])
def test_worker_non_list_content_events_is_protocol_error(tmp_path, content_events):
    result = {
        "ok": True,
        "finish_status": "completed",
        "events": [],
        "content_events": content_events,
    }

    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit(result))

    error = excinfo.value
    assert error.code == "ADAPTER_PROTOCOL_ERROR"
    assert "content_events" in error.message
    assert error.result == result


def test_worker_missing_events_list_is_protocol_error(tmp_path):
    result = {"ok": True, "finish_status": "completed"}

    with pytest.raises(WorkerError) as excinfo:
        run_fake_worker(tmp_path, emit(result))

    error = excinfo.value
    assert error.code == "ADAPTER_PROTOCOL_ERROR"
    assert "events" in error.message
