from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from support import (
    READ_PDF,
    REPO_ROOT,
    make_trace_dict,
    run_cli,
    write_json,
)
from toolcall_replay.assemble import assemble
from toolcall_replay.compare import inspect_trace
from toolcall_replay.runner import build_probe_payload, run_worker
from toolcall_replay.trace import trace_from_dict

CURRENT_ADAPTER = REPO_ROOT / "adapters" / "vllm_current.py"
LEGACY_ADAPTER = REPO_ROOT / "adapters" / "vllm_legacy.py"
INTERLEAVED = REPO_ROOT / "fixtures" / "qwen3" / "interleaved.json"


def current_python() -> Path:
    override = os.environ.get("TOOLCALL_REPLAY_CURRENT_PYTHON")
    path = (
        Path(override).expanduser()
        if override
        else REPO_ROOT / ".venv-current" / "bin" / "python"
    )
    if not path.exists():
        pytest.skip(f"current vLLM environment not found at {path}")
    return path


def test_no_tool_call_control_replays_cleanly(tmp_path) -> None:
    data = make_trace_dict(
        [],
        expected=[],
        chunks=[
            {"text": "The answer is 4.", "ids": [1]},
            {"text": "", "ids": [2], "finished": True},
        ],
        kind="synthetic",
    )
    path = write_json(tmp_path / "no-tool-call.json", data)

    inspected = run_cli("inspect", path, "--json")
    assert inspected.returncode == 0, inspected.stderr
    inspect_result = json.loads(inspected.stdout)
    assert inspect_result["status"] == "pass"
    assert inspect_result["calls"] == []
    assert inspect_result["checks"]["tool_count"]["status"] == "pass"

    replayed = run_cli(
        "replay",
        path,
        "--python",
        current_python(),
        "--adapter",
        CURRENT_ADAPTER,
        "--json",
    )
    assert replayed.returncode == 0, replayed.stderr
    assert replayed.stderr == ""
    result = json.loads(replayed.stdout)
    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["evidence"] == "replayed"
    assert result["calls"] == []
    assert result["findings"] == []
    assert result["replay"]["events"] == []
    assert result["replay"]["recorded_observation_match"] is True
    assert result["replay"]["finish_status"] == "completed"


def test_split_unicode_content_control_preserves_text(tmp_path) -> None:
    text_chunks = ["Grüße ", "☕😀", " naïve", ""]
    chunks = [
        {"text": text, "ids": [index + 1]}
        for index, text in enumerate(text_chunks)
    ]
    chunks[-1]["finished"] = True
    data = make_trace_dict(
        [],
        expected=[],
        chunks=chunks,
        kind="synthetic",
    )
    trace = trace_from_dict(data)

    run = run_worker(
        build_probe_payload(trace),
        python=current_python(),
        adapter=CURRENT_ADAPTER,
        timeout=120,
    )

    assert run["ok"] is True
    assert run["finish_status"] == "completed"
    assert run["events"] == []
    assert run["content_events"]
    assert "".join(event["text"] for event in run["content_events"]) == (
        "Grüße ☕😀 naïve"
    )
    step_texts = {event["step"]: event["text"] for event in run["content_events"]}
    assert step_texts[1] == "Grüße "
    assert step_texts[2] == "☕😀"
    assert step_texts[3] == " naïve"

    result = inspect_trace(
        trace,
        events=run["events"],
        evidence="replayed",
        finish_status=run["finish_status"],
    )
    assert result["status"] == "pass"
    assert result["calls"] == []
    assert result["findings"] == []


def test_interleaved_control_fixture_still_passes_from_disk() -> None:
    proc = run_cli("inspect", INTERLEAVED, "--json")
    assert proc.returncode == 0
    result = json.loads(proc.stdout)
    assert result["status"] == "pass"
    assert [call["name"] for call in result["calls"]] == ["read_pdf", "search"]
    assert result["calls"][0]["json"]["value"]["note"] == 'café ☕ "quoted"'
    assert result["calls"][1]["json"]["value"]["query"] == 'naïve "tools"'
    assert result["evidence"] == "synthetic"


def test_read_pdf_fixture_is_still_present_for_controls() -> None:
    assert READ_PDF.exists()
    proc = run_cli("inspect", READ_PDF, "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["status"] == "fail"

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


def test_issue_58227_reconstructed_markup_prose_survives_on_current_build() -> None:
    """Reconstructed from upstream tests/parser/engine/test_qwen3.py
    ::test_streaming_regression_issue_58227 (issue #58227). This is a
    reconstructed fixture and a locally measured result, not a re-run of the
    reporter's environment.
    """

    texts = [
        "Use <tool_call>\n",
        "<function=function_name\n",
        "Wait, let me call the real tool via ",
        "<tool_call>",
        ":\n",
        "<tool_call>\n",
        "<function=get_weather>\n",
        "<parameter=city>Tokyo</parameter>\n",
        "</function>\n",
        "</tool_call>",
        "",
    ]
    chunks = []
    for index, text in enumerate(texts):
        ids: list[int] = []
        if "<tool_call>" in text:
            ids.append(248058)
        if "</tool_call>" in text:
            ids.append(248059)
        if not ids:
            ids = [100 + index]
        chunk: dict[str, object] = {"text": text, "ids": ids}
        if index == len(texts) - 1:
            chunk["finished"] = True
            chunk["ids"] = [248046]
        chunks.append(chunk)
    data = make_trace_dict(
        [],
        expected=None,
        chunks=chunks,
        kind="synthetic",
        source=(
            "reconstructed from vLLM tests/parser/engine/test_qwen3.py "
            "test_streaming_regression_issue_58227 (issue #58227)"
        ),
    )
    data["request"]["tools"] = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    trace = trace_from_dict(data)
    payload = build_probe_payload(trace)

    current = run_worker(
        payload, python=current_python(), adapter=CURRENT_ADAPTER, timeout=120
    )
    legacy = run_worker(
        payload, python=legacy_python(), adapter=LEGACY_ADAPTER, timeout=120
    )

    assert current["ok"] is True and current["finish_status"] == "completed"
    current_calls = assemble(current["events"])
    last_current = current_calls[-1]
    assert last_current.name == "get_weather"
    assert json.loads(last_current.arguments) == {"city": "Tokyo"}
    assert last_current.arguments == '{"city": "Tokyo"}'

    assert legacy["ok"] is True and legacy["finish_status"] == "completed"
    legacy_calls = assemble(legacy["events"])
    assert all(call.name != "get_weather" for call in legacy_calls)
    assert any("function_name" in (call.name or "") for call in legacy_calls)
