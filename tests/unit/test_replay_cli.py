from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from support import (
    READ_PDF,
    REPO_ROOT,
    default_chunks,
    load_fixture,
    make_trace_dict,
    run_cli,
    write_json,
)

PASS_OBSERVED = [
    {
        "step": 2,
        "index": 0,
        "id": "call_recorded",
        "type": "function",
        "name": "read_pdf",
        "arguments": "",
    },
    {"step": 3, "index": 0, "arguments": '{"page":'},
    {"step": 4, "index": 0, "arguments": " 1}"},
]

PASS_EVENTS = [
    {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""},
    {"step": 3, "index": 0, "arguments": '{"page":'},
    {"step": 4, "index": 0, "arguments": " 1}"},
]

WORKER_EVENTS = [
    {
        "step": 2,
        "index": 0,
        "id": "call_worker",
        "type": "function",
        "name": "read_pdf",
        "arguments": "",
    },
    {"step": 3, "index": 0, "id": "call_worker", "arguments": '{"page":'},
    {"step": 4, "index": 0, "id": "call_worker", "arguments": " 1}"},
]

FAIL_EVENTS = [
    {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""},
    {"step": 3, "index": 0, "arguments": '{"page":'},
    {"step": 4, "index": 0, "arguments": " 1"},
]

LEGACY_ADAPTER = REPO_ROOT / "adapters" / "vllm_legacy.py"
LEGACY_COMMIT = "0decac0d96c42b49572498019f0a0e3600f50398"


def strict_json_loads(text: str) -> Any:
    def reject(name: str) -> Any:
        raise ValueError(f"{name} is not valid JSON")

    return json.loads(text, parse_constant=reject)


def parse_stdout_json(proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    lines = proc.stdout.splitlines()
    assert len(lines) == 1
    result = strict_json_loads(proc.stdout)
    assert isinstance(result, dict)
    return result


def worker_result(
    events: list[dict[str, Any]],
    *,
    finish_status: Any = "completed",
    **overrides: Any,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": True,
        "adapter": "fake_adapter",
        "interface": "fake_interface",
        "parser": "qwen3_coder",
        "finish_status": finish_status,
        "fingerprint": {
            "vllm_version": "test-version",
            "vllm_commit": "test-commit",
            "python": "3.12.0",
            "platform": "test-platform",
        },
        "events": events,
        "content_events": [{"step": 1, "text": "step-1"}],
        "error": None,
    }
    result.update(overrides)
    return result


def write_adapter(
    tmp_path: Path, script: str, name: str = "fake_adapter.py"
) -> Path:
    path = tmp_path / name
    path.write_text(script, encoding="utf-8")
    return path


def emit_script(
    result: Any,
    *,
    exit_code: int = 0,
    stderr: str = "",
) -> str:
    encoded = json.dumps(result, ensure_ascii=True)
    lines = ["import sys"]
    if stderr:
        lines.append(f"sys.stderr.write({stderr!r})")
        lines.append("sys.stderr.flush()")
    lines.append(f"sys.stdout.write({encoded!r} + '\\n')")
    lines.append("sys.stdout.flush()")
    lines.append(f"raise SystemExit({exit_code})")
    return "\n".join(lines) + "\n"


def replay_json(
    trace_path: Path,
    adapter: Path,
    *extra_args: Any,
    python: Path | str = sys.executable,
) -> subprocess.CompletedProcess[str]:
    return run_cli(
        "replay",
        trace_path,
        "--python",
        python,
        "--adapter",
        adapter,
        *extra_args,
        "--json",
    )


def replay_human(
    trace_path: Path,
    adapter: Path,
    *extra_args: Any,
    python: Path | str = sys.executable,
) -> subprocess.CompletedProcess[str]:
    return run_cli(
        "replay",
        trace_path,
        "--python",
        python,
        "--adapter",
        adapter,
        *extra_args,
    )


def legacy_python() -> Path:
    override = os.environ.get("TOOLCALL_REPLAY_LEGACY_PYTHON")
    path = (
        Path(override).expanduser()
        if override
        else REPO_ROOT / ".venv-legacy" / "bin" / "python"
    )
    if not path.exists():
        pytest.skip(f"legacy vLLM environment not found at {path}")
    return path


def test_replay_fake_worker_pass_json_metadata_and_evidence(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    content_events = [{"step": 1, "text": "step-1"}, {"step": 5, "text": ""}]
    adapter = write_adapter(
        tmp_path,
        emit_script(worker_result(WORKER_EVENTS, content_events=content_events)),
    )

    proc = replay_json(trace_path, adapter, "--timeout", "5")

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    result = parse_stdout_json(proc)
    assert result["schema_version"] == 1
    assert result["tool"] == "toolcall-replay"
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["findings"] == []
    assert result["error"] is None
    assert result["calls"][0]["name"] == "read_pdf"
    assert result["calls"][0]["arguments"] == '{"page": 1}'
    assert result["checks"]["completion"]["status"] == "pass"
    assert result["trace"]["path"] == str(trace_path)
    assert result["trace"]["complete"] is True

    replay = result["replay"]
    assert replay["adapter"] == "fake_adapter"
    assert replay["interface"] == "fake_interface"
    assert replay["parser"] == "qwen3_coder"
    assert replay["finish_status"] == "completed"
    assert replay["fingerprint"] == worker_result([])["fingerprint"]
    assert replay["events"] == WORKER_EVENTS
    assert replay["events"][0]["id"] == "call_worker"
    assert replay["content_events"] == content_events
    assert replay["recorded_observation_match"] is True
    assert replay["invocation"] == {
        "python": str(sys.executable),
        "adapter": str(adapter),
        "timeout": 5.0,
    }


def test_replay_fake_worker_human_pass_output(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    adapter = write_adapter(tmp_path, emit_script(worker_result(WORKER_EVENTS)))

    proc = replay_human(trace_path, adapter)

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert "Evidence: replayed" in proc.stdout
    assert (
        "Replay: adapter=fake_adapter interface=fake_interface "
        "parser=qwen3_coder finish_status=completed"
    ) in proc.stdout
    assert "Recorded observation: match" in proc.stdout
    assert "Result: PASS" in proc.stdout
    assert "exit 0" in proc.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(proc.stdout)


def test_replay_fake_worker_fail_json_and_human(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    adapter = write_adapter(tmp_path, emit_script(worker_result(FAIL_EVENTS)))

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 1, proc.stderr
    assert proc.stderr == ""
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert result["error"] is None
    assert [finding["code"] for finding in result["findings"]] == [
        "INVALID_ARGUMENT_JSON"
    ]
    assert result["calls"][0]["arguments"] == '{"page": 1'
    assert result["replay"]["recorded_observation_match"] is False
    assert result["replay"]["events"] == FAIL_EVENTS

    human = replay_human(trace_path, adapter)
    assert human.returncode == 1, human.stderr
    assert human.stderr == ""
    assert "Evidence: replayed" in human.stdout
    assert "Recorded observation: MISMATCH" in human.stdout
    assert "Result: FAIL" in human.stdout
    assert "exit 1" in human.stdout
    assert "[INVALID_ARGUMENT_JSON]" in human.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(human.stdout)


def test_replay_trace_without_observed_uses_replayed_evidence(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(None))
    adapter = write_adapter(tmp_path, emit_script(worker_result(WORKER_EVENTS)))

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 0, proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["findings"] == []
    assert result["error"] is None
    assert result["replay"]["recorded_observation_match"] is None
    assert result["replay"]["invocation"]["timeout"] == 120.0
    assert "MISSING_OBSERVED_FRAGMENTS" not in proc.stdout

    human = replay_human(trace_path, adapter)
    assert human.returncode == 0, human.stderr
    assert human.stderr == ""
    assert "Evidence: replayed" in human.stdout
    assert "Recorded observation: not recorded" in human.stdout
    assert "Result: PASS" in human.stdout
    assert "MISSING_OBSERVED_FRAGMENTS" not in human.stdout


def test_replay_worker_receives_input_only_payload(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    payload_path = tmp_path / "payload.json"
    encoded_result = json.dumps(worker_result(WORKER_EVENTS), ensure_ascii=True)
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "payload = json.load(sys.stdin)\n"
        f"Path({str(payload_path)!r}).write_text(json.dumps(payload), encoding='utf-8')\n"
        f"sys.stdout.write({encoded_result!r} + '\\n')\n"
        "sys.stdout.flush()\n"
    )
    adapter = write_adapter(tmp_path, script)

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert set(payload) == {
        "schema_version",
        "engine",
        "tokenizer",
        "request",
        "chunks",
    }
    assert "observed" not in payload
    assert "expected" not in payload
    assert payload["engine"] == {"parser": "qwen3_coder"}
    assert payload["schema_version"] == 1
    assert [chunk["text"] for chunk in payload["chunks"]] == [
        chunk["text"] for chunk in make_trace_dict(PASS_OBSERVED)["chunks"]
    ]
    assert parse_stdout_json(proc)["status"] == "pass"


@pytest.mark.parametrize("case", ["missing_python", "missing_adapter"])
def test_replay_worker_adapter_unavailable_json_and_human(tmp_path, case) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    if case == "missing_python":
        adapter = write_adapter(tmp_path, emit_script(worker_result(WORKER_EVENTS)))
        python: Path | str = tmp_path / "missing-python"
    else:
        adapter = tmp_path / "missing-adapter.py"
        python = sys.executable

    proc = replay_json(trace_path, adapter, python=python)
    assert proc.returncode == 2
    assert "ADAPTER_UNAVAILABLE" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["status"] == "error"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["findings"] == []
    assert result["error"]["code"] == "ADAPTER_UNAVAILABLE"
    assert result["error"]["message"]
    assert result["replay"] is None
    assert result["trace"]["complete"] is True

    human = replay_human(trace_path, adapter, python=python)
    assert human.returncode == 2
    assert human.stdout == ""
    assert "ADAPTER_UNAVAILABLE" in human.stderr


def test_replay_worker_timeout_is_adapter_timeout(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    adapter = write_adapter(tmp_path, "import time\ntime.sleep(5)\n")

    proc = replay_json(trace_path, adapter, "--timeout", "0.2")

    assert proc.returncode == 2
    assert "ADAPTER_TIMEOUT" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["status"] == "error"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["findings"] == []
    assert result["error"]["code"] == "ADAPTER_TIMEOUT"
    assert "timed out" in result["error"]["message"]
    assert result["replay"] is None


NAN_SCRIPT = (
    "import sys\n"
    "sys.stdout.write('{\"ok\": true, \"finish_status\": \"completed\", "
    "\"events\": [], \"fingerprint\": {\"value\": NaN}}\\n')\n"
)

OVERFLOW_SCRIPT = (
    "import sys\n"
    "sys.stdout.write('{\"ok\": true, \"finish_status\": \"completed\", "
    "\"events\": [], \"fingerprint\": {\"value\": 1e400}}\\n')\n"
)


@pytest.mark.parametrize(
    ("name", "script", "needle"),
    [
        ("garbage", 'print("not json")\n', "valid JSON"),
        ("empty", "pass\n", "JSON object"),
        ("nan", NAN_SCRIPT, "NaN"),
        ("overflow", OVERFLOW_SCRIPT, "non-finite"),
    ],
)
def test_replay_worker_unparseable_output_is_protocol_error(
    tmp_path, name, script, needle
) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    adapter = write_adapter(tmp_path, script, name=f"{name}.py")

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 2
    assert "ADAPTER_PROTOCOL_ERROR" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["status"] == "error"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["findings"] == []
    assert result["error"]["code"] == "ADAPTER_PROTOCOL_ERROR"
    assert needle in result["error"]["message"]
    assert result["error"]["details"]["returncode"] == 0
    assert result["replay"] is None


@pytest.mark.parametrize(
    ("name", "result_factory", "needle"),
    [
        (
            "missing_events",
            lambda: {
                "ok": True,
                "adapter": "fake_adapter",
                "interface": "fake_interface",
                "parser": "qwen3_coder",
                "finish_status": "completed",
                "fingerprint": {"vllm_version": "test-version"},
            },
            "events",
        ),
        (
            "invalid_event_step",
            lambda: worker_result([{"step": 0, "index": 0}]),
            "event 0",
        ),
        (
            "invalid_event_arguments",
            lambda: worker_result(
                [{"step": 1, "index": 0, "arguments": {"not": "a string"}}]
            ),
            "event 0",
        ),
    ],
)
def test_replay_worker_invalid_result_structure_is_protocol_error(
    tmp_path, name, result_factory, needle
) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    adapter = write_adapter(
        tmp_path, emit_script(result_factory()), name=f"{name}.py"
    )

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 2
    assert "ADAPTER_PROTOCOL_ERROR" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["status"] == "error"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["findings"] == []
    assert result["error"]["code"] == "ADAPTER_PROTOCOL_ERROR"
    assert needle in result["error"]["message"]
    assert result["error"]["details"]["returncode"] == 0


@pytest.mark.parametrize(
    ("stage", "error_type", "message"),
    [
        ("setup", "ValidationError", "bad request"),
        ("input", "InvalidInput", "stdin is bad"),
    ],
)
def test_replay_worker_setup_and_input_errors_are_adapter_errors(
    tmp_path, stage, error_type, message
) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    worker_error = {
        "type": error_type,
        "message": message,
        "stage": stage,
    }
    result_payload = worker_result(
        [],
        finish_status="error",
        ok=False,
        content_events=[],
        error=worker_error,
    )
    adapter = write_adapter(
        tmp_path,
        emit_script(result_payload, stderr="worker diagnostic\n"),
        name=f"{stage}.py",
    )

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 2
    assert "ADAPTER_ERROR" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["status"] == "error"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["findings"] == []
    assert result["calls"] == []
    assert result["error"]["code"] == "ADAPTER_ERROR"
    assert stage in result["error"]["message"]
    assert message in result["error"]["message"]
    details = result["error"]["details"]
    assert details["returncode"] == 0
    assert details["worker_error"] == worker_error
    assert "worker diagnostic" in details["stderr_tail"]
    assert result["replay"]["adapter"] == "fake_adapter"
    assert result["replay"]["finish_status"] == "error"
    assert result["replay"]["recorded_observation_match"] is None

    if stage == "setup":
        human = replay_human(trace_path, adapter)
        assert human.returncode == 2
        assert human.stdout == ""
        assert "ADAPTER_ERROR" in human.stderr


def parser_exception_payload(
    *,
    step: Any = 4,
    message: str = "parser boom",
    error_type: str = "ValueError",
) -> dict[str, Any]:
    worker_error: dict[str, Any] = {
        "type": error_type,
        "message": message,
        "stage": "extract_tool_calls_streaming",
    }
    if step is not None:
        worker_error["step"] = step
    return {
        "ok": False,
        "adapter": "fake_adapter",
        "interface": "extract_tool_calls_streaming",
        "parser": "qwen3_coder",
        "finish_status": "error",
        "fingerprint": {"vllm_version": "test-version"},
        "events": [
            {
                "step": 2,
                "index": 0,
                "id": "call_partial",
                "name": "read_pdf",
                "arguments": "",
            }
        ],
        "content_events": [{"step": 1, "text": "step-1"}],
        "error": worker_error,
    }


def test_replay_worker_parser_exception_is_fail_exit_one(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(None))
    payload = parser_exception_payload()
    adapter = write_adapter(tmp_path, emit_script(payload))

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 1, proc.stderr
    assert proc.stderr == ""
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert result["checks"] == {}
    assert result["calls"] == []
    assert result["error"] is None
    assert len(result["findings"]) == 1
    finding = result["findings"][0]
    assert finding["code"] == "PARSER_EXCEPTION"
    assert finding["severity"] == "error"
    assert finding["index"] is None
    assert finding["step"] == 4
    assert "ValueError" in finding["message"]
    assert "parser boom" in finding["message"]
    assert "step 4" in finding["message"]
    assert finding["details"] == payload["error"]
    replay = result["replay"]
    assert replay["adapter"] == "fake_adapter"
    assert replay["interface"] == "extract_tool_calls_streaming"
    assert replay["parser"] == "qwen3_coder"
    assert replay["finish_status"] == "error"
    assert replay["fingerprint"] == payload["fingerprint"]
    assert replay["events"] == payload["events"]
    assert replay["content_events"] == payload["content_events"]
    assert replay["recorded_observation_match"] is None
    assert replay["invocation"]["python"] == str(sys.executable)
    assert replay["invocation"]["adapter"] == str(adapter)
    assert replay["invocation"]["timeout"] == 120.0

    human = replay_human(trace_path, adapter)
    assert human.returncode == 1, human.stderr
    assert human.stderr == ""
    assert "[PARSER_EXCEPTION]" in human.stdout
    assert "Result: FAIL" in human.stdout
    assert "exit 1" in human.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(human.stdout)


def test_replay_parser_exception_without_step_uses_none(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(None))
    payload = parser_exception_payload(step=None, message="boom", error_type="RuntimeError")
    adapter = write_adapter(tmp_path, emit_script(payload))

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 1, proc.stderr
    result = parse_stdout_json(proc)
    finding = result["findings"][0]
    assert finding["code"] == "PARSER_EXCEPTION"
    assert finding["step"] is None
    assert finding["message"] == (
        "parser raised RuntimeError during extract_tool_calls_streaming: boom"
    )
    assert finding["details"] == payload["error"]


def test_replay_parser_stage_with_nonzero_exit_is_adapter_error(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(None))
    payload = parser_exception_payload()
    adapter = write_adapter(
        tmp_path,
        emit_script(payload, exit_code=2, stderr="parse traceback\n"),
    )

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 2
    assert "ADAPTER_ERROR" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["status"] == "error"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["findings"] == []
    assert result["error"] is not None
    assert result["error"]["code"] == "ADAPTER_ERROR"
    assert result["error"]["details"]["returncode"] == 2
    assert result["error"]["details"]["worker_error"] == payload["error"]
    assert "parse traceback" in result["error"]["details"]["stderr_tail"]
    assert result["replay"]["adapter"] == "fake_adapter"
    assert result["replay"]["recorded_observation_match"] is None


def write_bad_trace(tmp_path: Path, case: str) -> tuple[Path, str]:
    if case == "truncated":
        path = tmp_path / "truncated.json"
        path.write_text('{"schema_version": 1, "chunks": [', encoding="utf-8")
        return path, "INVALID_TRACE_JSON"
    if case == "bad_index":
        data = load_fixture()
        data["observed"][0]["index"] = -1
        return write_json(tmp_path / "bad-index.json", data), "INVALID_TRACE"
    return tmp_path / "missing-trace.json", "TRACE_NOT_FOUND"


@pytest.mark.parametrize("case", ["truncated", "bad_index", "missing"])
def test_replay_invalid_trace_precedes_missing_worker_paths(tmp_path, case) -> None:
    trace_path, expected_code = write_bad_trace(tmp_path, case)
    missing_python = tmp_path / "missing-python"
    missing_adapter = tmp_path / "missing-adapter.py"

    proc = replay_json(trace_path, missing_adapter, python=missing_python)

    assert proc.returncode == 2
    assert expected_code in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["status"] == "invalid"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["error"]["code"] == expected_code
    assert result["findings"] == []
    assert result["calls"] == []
    assert result["replay"] is None
    assert result["trace"]["path"] == str(trace_path)

    human = replay_human(trace_path, missing_adapter, python=missing_python)
    assert human.returncode == 2
    assert human.stdout == ""
    assert expected_code in human.stderr


def test_replay_invalid_trace_never_runs_worker(tmp_path) -> None:
    data = load_fixture()
    data["observed"][0]["index"] = -1
    trace_path = write_json(tmp_path / "bad-index.json", data)
    sentinel = tmp_path / "worker-ran.txt"
    script = (
        "from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('ran', encoding='utf-8')\n"
        + emit_script(worker_result(WORKER_EVENTS))
    )
    adapter = write_adapter(tmp_path, script)

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 2
    assert parse_stdout_json(proc)["error"]["code"] == "INVALID_TRACE"
    assert not sentinel.exists()


@pytest.mark.parametrize("timeout_value", ["abc", "0", "-1", "nan", "inf"])
def test_replay_rejects_invalid_timeout_before_worker(
    tmp_path, timeout_value
) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    sentinel = tmp_path / "worker-ran.txt"
    script = (
        "from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('ran', encoding='utf-8')\n"
        + emit_script(worker_result(WORKER_EVENTS))
    )
    adapter = write_adapter(tmp_path, script)

    proc = replay_json(trace_path, adapter, "--timeout", timeout_value)

    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "usage:" in proc.stderr.lower()
    assert "timeout" in proc.stderr.lower()
    assert not sentinel.exists()


def test_replay_missing_required_flags_exit_two(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    adapter = write_adapter(tmp_path, emit_script(worker_result(WORKER_EVENTS)))
    cases = [
        ["replay", trace_path, "--json"],
        ["replay", trace_path, "--adapter", adapter, "--json"],
        ["replay", trace_path, "--python", sys.executable, "--json"],
        ["replay", "--python", sys.executable, "--adapter", adapter, "--json"],
        ["replay", trace_path],
    ]
    for args in cases:
        proc = run_cli(*args)
        assert proc.returncode == 2, args
        assert proc.stdout == "", args
        assert "usage:" in proc.stderr.lower(), args


def test_replay_empty_events_with_expected_call_is_missing_call(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(None))
    adapter = write_adapter(
        tmp_path, emit_script(worker_result([], content_events=[]))
    )

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 1, proc.stderr
    assert proc.stderr == ""
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert result["error"] is None
    assert result["checks"]["tool_count"]["status"] == "fail"
    assert len(result["findings"]) == 1
    finding = result["findings"][0]
    assert finding["code"] == "MISSING_CALL"
    assert finding["index"] == 0
    assert finding["step"] is None
    assert finding["details"]["expected"] == {
        "index": 0,
        "name": "read_pdf",
        "arguments": {"page": 1},
    }
    assert result["replay"]["recorded_observation_match"] is None
    assert result["replay"]["events"] == []


def test_replay_no_expected_calls_and_empty_events_passes(tmp_path) -> None:
    trace_path = write_json(
        tmp_path / "trace.json", make_trace_dict(None, expected=[])
    )
    adapter = write_adapter(
        tmp_path, emit_script(worker_result([], content_events=[]))
    )

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 0, proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["findings"] == []
    assert result["error"] is None
    assert result["checks"]["tool_count"]["status"] == "pass"


def test_replay_incomplete_finish_status_exits_two(tmp_path) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    adapter = write_adapter(
        tmp_path,
        emit_script(worker_result(PASS_EVENTS, finish_status="incomplete")),
    )

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 2
    assert "INCOMPLETE_TRACE" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["findings"] == []
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["error"]["details"]["finish_status"] == "incomplete"
    assert result["error"]["details"]["reason"] == "finish_status_not_completed"
    assert result["trace"]["complete"] is False
    assert result["replay"]["finish_status"] == "incomplete"
    assert result["replay"]["recorded_observation_match"] is True

    human = replay_human(trace_path, adapter)
    assert human.returncode == 2
    assert human.stdout != ""
    assert "Result: INCOMPLETE" in human.stdout
    assert "exit 2" in human.stdout
    assert "INCOMPLETE_TRACE" in human.stdout
    assert "INCOMPLETE_TRACE" in human.stderr
    with pytest.raises(json.JSONDecodeError):
        json.loads(human.stdout)


@pytest.mark.parametrize("variant", ["missing", "bogus", "null"])
def test_replay_missing_or_invalid_finish_status_is_protocol_error(
    tmp_path, variant
) -> None:
    trace_path = write_json(tmp_path / "trace.json", make_trace_dict(PASS_OBSERVED))
    payload = worker_result(WORKER_EVENTS)
    if variant == "missing":
        del payload["finish_status"]
    elif variant == "bogus":
        payload["finish_status"] = "done"
    else:
        payload["finish_status"] = None
    adapter = write_adapter(
        tmp_path, emit_script(payload), name=f"finish-{variant}.py"
    )

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 2
    assert "ADAPTER_PROTOCOL_ERROR" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["status"] == "error"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["findings"] == []
    assert result["error"]["code"] == "ADAPTER_PROTOCOL_ERROR"
    assert "finish_status" in result["error"]["message"]
    assert result["error"]["details"]["returncode"] == 0
    assert result["replay"]["adapter"] == "fake_adapter"
    assert result["replay"]["finish_status"] == payload.get("finish_status")


def test_replay_incomplete_trace_with_completed_worker_is_incomplete(tmp_path) -> None:
    chunks = default_chunks()
    del chunks[-1]["finished"]
    trace_path = write_json(
        tmp_path / "trace.json",
        make_trace_dict(PASS_OBSERVED, chunks=chunks),
    )
    adapter = write_adapter(
        tmp_path,
        emit_script(worker_result(PASS_EVENTS, finish_status="completed")),
    )

    proc = replay_json(trace_path, adapter)

    assert proc.returncode == 2
    assert "INCOMPLETE_TRACE" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["findings"] == []
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["error"]["details"]["finish_status"] == "completed"
    assert result["error"]["details"]["reason"] == "missing_finish_event"
    assert result["trace"]["complete"] is False
    assert result["replay"]["finish_status"] == "completed"
    assert result["replay"]["recorded_observation_match"] is True


def test_live_legacy_replay_read_pdf_json_and_human() -> None:
    python = legacy_python()
    if not LEGACY_ADAPTER.exists():
        pytest.skip(f"legacy adapter not found at {LEGACY_ADAPTER}")

    proc = replay_json(
        READ_PDF,
        LEGACY_ADAPTER,
        "--timeout",
        "300",
        python=python,
    )
    assert proc.returncode == 1, proc.stderr
    assert proc.stderr == ""
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert result["error"] is None
    assert [finding["code"] for finding in result["findings"]] == [
        "INVALID_ARGUMENT_JSON"
    ]
    assert result["calls"][0]["arguments"] == '{"page": 1'
    replay = result["replay"]
    assert replay["adapter"] == "vllm_legacy"
    assert replay["interface"] == "extract_tool_calls_streaming"
    assert replay["parser"] == "qwen3_coder"
    assert replay["finish_status"] == "completed"
    assert replay["recorded_observation_match"] is True
    assert replay["fingerprint"]["vllm_commit"] == LEGACY_COMMIT
    assert replay["events"]
    assert any("id" in event for event in replay["events"])
    assert replay["content_events"]

    human = replay_human(
        READ_PDF,
        LEGACY_ADAPTER,
        "--timeout",
        "300",
        python=python,
    )
    assert human.returncode == 1, human.stderr
    assert human.stderr == ""
    assert "Recorded observation: match" in human.stdout
    assert "Evidence: replayed" in human.stdout
    assert "Result: FAIL" in human.stdout
    assert "INVALID_ARGUMENT_JSON" in human.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(human.stdout)


def test_live_legacy_replay_incomplete_trace_reports_incomplete(tmp_path) -> None:
    python = legacy_python()
    if not LEGACY_ADAPTER.exists():
        pytest.skip(f"legacy adapter not found at {LEGACY_ADAPTER}")
    data = load_fixture()
    del data["chunks"][-1]["finished"]
    trace_path = write_json(tmp_path / "read_pdf_incomplete.json", data)

    proc = replay_json(
        trace_path,
        LEGACY_ADAPTER,
        "--timeout",
        "300",
        python=python,
    )

    assert proc.returncode == 2, proc.stderr
    assert "INCOMPLETE_TRACE" in proc.stderr
    result = parse_stdout_json(proc)
    assert result["command"] == "replay"
    assert result["evidence"] == "replayed"
    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["error"]["details"]["finish_status"] == "incomplete"
    assert result["trace"]["complete"] is False
    assert result["replay"]["finish_status"] == "incomplete"
    assert result["replay"]["adapter"] == "vllm_legacy"
