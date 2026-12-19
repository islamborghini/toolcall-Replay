from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from support import REPO_ROOT
from toolcall_replay.trace import trace_from_dict

CAPTURE_PATH = REPO_ROOT / "adapters" / "capture.py"


def load_capture_module():
    name = "toolcall_replay_capture_adapter_under_test"
    spec = importlib.util.spec_from_file_location(name, CAPTURE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


cap = load_capture_module()

FAKE_REQUEST = {
    "model": "fake-model",
    "messages": [],
    "tool_choice": "auto",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "noop",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                },
            },
        }
    ],
}


class FakeStep(NamedTuple):
    delta: object
    finish_reason: str | None


class FakeTokenizer:
    def get_vocab(self):
        return {"<tool_call>": 100}


class FakeRequest:
    def __init__(self, data):
        self._data = data

    def model_dump(self, **kwargs):
        return copy.deepcopy(self._data)


def fake_delta(content=None, tool_calls=None):
    return SimpleNamespace(content=content, reasoning=None, role=None, tool_calls=tool_calls or [])


def fake_tool_call(index=0, call_id="call-1", call_type="function", name=None, arguments=None):
    return SimpleNamespace(
        index=index,
        id=call_id,
        type=call_type,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


class FakeParser:
    def __init__(self, tool_name="noop"):
        self.tool_name = tool_name
        self.model_tokenizer = FakeTokenizer()
        self.seen = []

    def parse_delta(
        self,
        delta_text,
        delta_token_ids,
        request,
        prompt_token_ids=None,
        *,
        finished=False,
    ):
        self.seen.append(
            {
                "text": delta_text,
                "ids": list(delta_token_ids),
                "prompt_token_ids": prompt_token_ids,
                "finished": finished,
            }
        )
        if delta_text.startswith("n:"):
            return fake_delta(tool_calls=[fake_tool_call(name=delta_text[2:], arguments=None)])
        if delta_text.startswith("a:"):
            return fake_delta(
                tool_calls=[fake_tool_call(call_id=None, name=None, arguments=delta_text[2:])]
            )
        if delta_text.startswith("c:"):
            return fake_delta(content=delta_text[2:])
        return None


class FakeProcessor:
    def __init__(self, parser, request_data=None):
        self.parser = parser
        self.request = FakeRequest(copy.deepcopy(request_data or FAKE_REQUEST))
        self.step_calls = 0

    def step(self, delta_text, delta_token_ids, finish_reason, prompt_token_ids):
        self.step_calls += 1
        delta = None
        if delta_text:
            delta = self.parser.parse_delta(
                delta_text=delta_text,
                delta_token_ids=delta_token_ids,
                request=self.request,
                prompt_token_ids=prompt_token_ids,
                finished=finish_reason is not None,
            )
        return FakeStep(delta, finish_reason)


def drive(processor, steps):
    return [
        processor.step(text, ids, finish, prompt)
        for text, ids, finish, prompt in steps
    ]


COMPLETE_STEPS = [
    ("n:noop", [1], None, []),
    ('a:{"x": ', [2], None, []),
    ("a:1}", [3], None, []),
    ("", [4], "stop", []),
]


def attach(manager, processor, trace_id, name="noop", **kwargs):
    return manager.attach(
        processor,
        trace_id=trace_id,
        mode="unit_test",
        request_data=FAKE_REQUEST,
        tokenizer_vocab={"<tool_call>": 100},
        parser_settings={
            "tool_parser": "qwen3_coder",
            "enable_auto_tools": True,
            "thinking": False,
            "engine_interface": "Parser.parse_delta",
        },
        tool_schemas=FAKE_REQUEST["tools"],
        tokenizer_revision="stub-v1",
        prompt_state_limitation="unit-test limitation",
        **kwargs,
    )


def test_snapshot_delta_copies_values_and_preserves_none() -> None:
    delta = SimpleNamespace(
        role="assistant",
        content="hello",
        reasoning=None,
        tool_calls=[
            fake_tool_call(
                index=0, call_id="call_1", name="read_pdf", arguments='{"page": 1}'
            )
        ],
    )

    snapshot = cap.snapshot_delta(delta)

    assert cap.snapshot_delta(None) is None
    assert snapshot == {
        "role": "assistant",
        "content": "hello",
        "reasoning": None,
        "tool_calls": [
            {
                "index": 0,
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_pdf", "arguments": '{"page": 1}'},
            }
        ],
    }
    delta.content = "mutated"
    delta.tool_calls[0].function.arguments = "MUTATED"
    delta.tool_calls[0].id = "call_mutated"
    assert snapshot["content"] == "hello"
    assert snapshot["tool_calls"][0]["function"]["arguments"] == '{"page": 1}'
    assert snapshot["tool_calls"][0]["id"] == "call_1"

    empty = SimpleNamespace(content=None, reasoning=None, role=None, tool_calls=None)
    assert cap.snapshot_delta(empty)["tool_calls"] == []


def test_assembly_handles_split_fragments_and_flags_invalid_json() -> None:
    snapshots = [
        (1, {"tool_calls": [{"index": 0, "function": {"name": "no", "arguments": None}}]}),
        (2, {"tool_calls": [{"index": 1, "function": {"name": "lookup", "arguments": "{}"}}]}),
        (3, {"tool_calls": [{"index": 0, "function": {"name": "op", "arguments": '{"x": '}}]}),
        (4, {"tool_calls": [{"index": 0, "function": {"name": None, "arguments": "1}"}}]}),
        (5, {"tool_calls": [{"index": 2, "function": {"name": "bad", "arguments": "[1]"}}]}),
        (6, {"tool_calls": [{"index": 3, "function": {"name": "broken", "arguments": '{"x": 1'}}]}),
    ]

    calls = cap._assemble_snapshot_calls(snapshots)

    assert [call["index"] for call in calls] == [0, 1, 2, 3]
    assert calls[0]["name"] == "noop"
    assert calls[0]["arguments"] == '{"x": 1}'
    assert calls[0]["json_valid"] is True
    assert calls[0]["value"] == {"x": 1}
    assert calls[1]["name"] == "lookup"
    assert calls[1]["json_valid"] is True
    assert calls[2]["json_valid"] is False
    assert calls[2]["value"] is None
    assert "not a JSON object" in calls[2]["error"]
    assert calls[3]["json_valid"] is False
    assert calls[3]["error"]


def test_capture_records_all_layers_and_validates_as_trace(tmp_path) -> None:
    manager = cap.CaptureManager(tmp_path, vllm_info={"vllm_version": "test"})
    processor = FakeProcessor(FakeParser())

    capture = attach(manager, processor, "trace-complete")
    drive(processor, COMPLETE_STEPS)

    assert capture.finalized is True
    document = capture.last_document
    assert document is not None
    trace = trace_from_dict(document)
    assert trace.kind == "recorded"
    assert trace.is_complete is True
    assert [chunk.text for chunk in trace.chunks] == [
        "n:noop",
        'a:{"x": ',
        "a:1}",
        "",
    ]
    assert trace.chunks[-1].finished is True
    assert trace.expected is not None
    assert trace.expected[0].name == "noop"
    assert trace.expected[0].arguments == {"x": 1}
    assert [event.model_dump(exclude_none=True) for event in trace.observed] == [
        {"step": 1, "index": 0, "id": "call-1", "name": "noop"},
        {"step": 2, "index": 0, "arguments": '{"x": '},
        {"step": 3, "index": 0, "arguments": "1}"},
    ]

    meta = document["capture"]
    assert meta["trace_id"] == "trace-complete"
    assert meta["mode"] == "unit_test"
    assert meta["choice_index"] == 0
    assert meta["completion_status"] == "completed"
    assert meta["finish_reason"] == "stop"
    assert meta["overflow"] is False
    assert meta["model"] == "fake-model"
    assert meta["tokenizer"]["revision"] == "stub-v1"
    assert meta["parser_settings"]["tool_parser"] == "qwen3_coder"
    assert meta["tool_schemas"] == FAKE_REQUEST["tools"]
    assert meta["prompt_state"] == {
        "prompt_token_ids": [],
        "available": True,
        "limitation": "unit-test limitation",
    }
    assert meta["limitations"] == ["unit-test limitation"]
    assert meta["filtering"] == {
        "parser_call_count": 1,
        "client_call_count": 1,
        "policy_filtered": False,
    }
    assert meta["final"]["parser_calls"] == meta["final"]["client_calls"]
    assert meta["final"]["parser_calls"][0]["arguments"] == '{"x": 1}'
    assert meta["final"]["parser_calls"][0]["value"] == {"x": 1}
    assert meta["buffer"]["captured_events"] == 4
    assert meta["hook"]["name"] == cap.HOOK_NAME
    assert meta["hook"]["pinned_commit"] == cap.PINNED_COMMIT
    assert meta["last_error"] is None

    events = meta["events"]
    assert len(events) == 4
    assert events[0]["ordinal"] == 1
    assert events[0]["parse_delta_input"] == {
        "delta_text": "n:noop",
        "delta_token_ids": [1],
        "prompt_token_ids": [],
        "finished": False,
    }
    assert events[0]["parse_delta_output"]["tool_calls"][0]["function"]["name"] == "noop"
    assert events[0]["step_output"]["delta"]["tool_calls"][0]["function"]["name"] == "noop"
    assert events[0]["step_output"]["finish_reason"] is None
    assert events[3]["parse_delta_input"] is None
    assert events[3]["parse_delta_output"] is None
    assert events[3]["step_output"] == {"delta": None, "finish_reason": "stop"}

    out_file = tmp_path / "trace-complete.json"
    assert out_file.exists()
    assert json.loads(out_file.read_text(encoding="utf-8")) == document
    assert not list(tmp_path.glob(".capture-*"))
    assert list(tmp_path.iterdir()) == [out_file]


def test_buffer_overflow_marks_trace_incomplete_and_bounds_events(tmp_path) -> None:
    manager = cap.CaptureManager(
        tmp_path,
        limits=cap.BufferLimits(max_events=2),
        vllm_info={"vllm_version": "test"},
    )
    processor = FakeProcessor(FakeParser())

    capture = attach(manager, processor, "trace-overflow")
    drive(processor, COMPLETE_STEPS)

    document = capture.last_document
    assert document is not None
    meta = document["capture"]
    assert meta["completion_status"] == "overflow"
    assert meta["overflow"] is True
    assert len(meta["events"]) == 2
    assert meta["buffer"]["captured_events"] == 2
    assert meta["buffer"]["max_events"] == 2
    assert any("overflow" in item for item in meta["limitations"])
    assert len(document["chunks"]) == 2
    assert all(not chunk.get("finished") for chunk in document["chunks"])
    trace = trace_from_dict(document)
    assert trace.is_complete is False
    assert capture.output_path is not None


def test_char_limit_overflow(tmp_path) -> None:
    manager = cap.CaptureManager(
        tmp_path,
        limits=cap.BufferLimits(max_events=10, max_chars=5),
        vllm_info={},
    )
    processor = FakeProcessor(FakeParser())
    capture = attach(manager, processor, "trace-chars")
    drive(processor, COMPLETE_STEPS[:1])

    meta = capture.last_document["capture"]
    assert meta["completion_status"] == "overflow"
    assert meta["events"] == []
    assert meta["buffer"]["captured_events"] == 0


def test_cancelled_stream_is_marked_cancelled_and_incomplete(tmp_path) -> None:
    manager = cap.CaptureManager(tmp_path, vllm_info={})
    processor = FakeProcessor(FakeParser())
    capture = attach(manager, processor, "trace-cancel")
    drive(processor, COMPLETE_STEPS[:2])
    assert capture.finalized is False

    document = manager.cancel("trace-cancel", "client disconnected")

    assert document is not None
    meta = document["capture"]
    assert meta["completion_status"] == "cancelled"
    assert meta["finish_reason"] is None
    assert len(meta["events"]) == 2
    assert any("cancelled" in item for item in meta["limitations"])
    trace = trace_from_dict(document)
    assert trace.is_complete is False
    assert (tmp_path / "trace-cancel.json").exists()


def test_capture_write_failure_does_not_break_processor(tmp_path) -> None:
    baseline_processor = FakeProcessor(FakeParser())
    baseline_outputs = [
        {"delta": cap.snapshot_delta(step.delta), "finish_reason": step.finish_reason}
        for step in drive(baseline_processor, COMPLETE_STEPS)
    ]

    blocker = tmp_path / "not-a-directory"
    blocker.write_text("blocked", encoding="utf-8")
    manager = cap.CaptureManager(blocker, vllm_info={})
    processor = FakeProcessor(FakeParser())

    capture = attach(manager, processor, "trace-fail")
    outputs = [
        {"delta": cap.snapshot_delta(step.delta), "finish_reason": step.finish_reason}
        for step in drive(processor, COMPLETE_STEPS)
    ]

    assert outputs == baseline_outputs
    assert capture.last_error is not None
    assert "FileExistsError" in capture.last_error or "File" in capture.last_error
    assert manager.errors
    assert capture.output_path is None
    assert blocker.is_file()


def test_parser_exception_is_recorded_and_propagates(tmp_path) -> None:
    class ExplodingParser(FakeParser):
        def parse_delta(self, *args, **kwargs):
            raise RuntimeError("parser boom")

    manager = cap.CaptureManager(tmp_path, vllm_info={})
    processor = FakeProcessor(ExplodingParser())
    capture = attach(manager, processor, "trace-error")

    with pytest.raises(RuntimeError, match="parser boom"):
        drive(processor, COMPLETE_STEPS[:1])

    document = capture.last_document
    assert document is not None
    meta = document["capture"]
    assert meta["completion_status"] == "error"
    assert meta["last_error"].startswith("step raised RuntimeError")
    assert meta["events"][0]["parse_error"] == {
        "type": "RuntimeError",
        "message": "parser boom",
    }
    assert meta["events"][0]["parse_delta_output"] is None
    trace = trace_from_dict(document)
    assert trace.is_complete is False


def test_two_requests_keep_separate_buffers_and_files(tmp_path) -> None:
    manager = cap.CaptureManager(tmp_path, vllm_info={})
    processor_a = FakeProcessor(FakeParser("alpha"))
    processor_b = FakeProcessor(FakeParser("beta"))
    capture_a = attach(manager, processor_a, "req-a")
    capture_b = attach(manager, processor_b, "req-b")

    steps_a = [
        ("n:alpha", [1], None, []),
        ('a:{"x": 1}', [2], None, []),
        ("", [3], "stop", []),
    ]
    steps_b = [
        ("n:beta", [10], None, []),
        ('a:{"x": 2}', [11], None, []),
        ("", [12], "stop", []),
    ]
    # Interleave the two requests step by step.
    for index in range(3):
        processor_a.step(*steps_a[index])
        processor_b.step(*steps_b[index])

    doc_a = json.loads((tmp_path / "req-a.json").read_text(encoding="utf-8"))
    doc_b = json.loads((tmp_path / "req-b.json").read_text(encoding="utf-8"))
    assert capture_a.last_document == doc_a
    assert capture_b.last_document == doc_b
    assert doc_a["capture"]["trace_id"] == "req-a"
    assert doc_b["capture"]["trace_id"] == "req-b"
    assert [c["name"] for c in doc_a["capture"]["final"]["parser_calls"]] == ["alpha"]
    assert [c["name"] for c in doc_b["capture"]["final"]["parser_calls"]] == ["beta"]
    assert doc_a["capture"]["final"]["parser_calls"][0]["value"] == {"x": 1}
    assert doc_b["capture"]["final"]["parser_calls"][0]["value"] == {"x": 2}
    assert all(
        event["delta_text"] in {"n:alpha", 'a:{"x": 1}', ""}
        for event in doc_a["capture"]["events"]
    )
    assert all(
        event["delta_text"] in {"n:beta", 'a:{"x": 2}', ""}
        for event in doc_b["capture"]["events"]
    )
    assert manager._captures == {}


def test_env_gating_and_hook_refusal_without_vllm(monkeypatch) -> None:
    assert cap.capture_enabled({}) is False
    assert cap.capture_enabled({"TOOLCALL_REPLAY_CAPTURE": "0"}) is False
    for value in ("1", "true", "TRUE", "yes", "on"):
        assert cap.capture_enabled({"TOOLCALL_REPLAY_CAPTURE": value}) is True

    assert cap.install_server_capture_hook(env={}) is False
    # The core test environment has no vLLM; the version-pinned hook refuses.
    monkeypatch.delenv("TOOLCALL_REPLAY_CAPTURE", raising=False)
    assert cap.install_server_capture_hook(env={"TOOLCALL_REPLAY_CAPTURE": "1"}) is False
    assert cap.check_version_pin()["ok"] is False

def test_output_path_override_writes_exact_destination(tmp_path) -> None:
    manager = cap.CaptureManager(tmp_path, vllm_info={})
    processor = FakeProcessor(FakeParser())
    destination = tmp_path / "custom-name.json"
    capture = attach(
        manager, processor, "different-trace-id", output_path=destination
    )

    drive(processor, COMPLETE_STEPS)

    assert destination.exists()
    assert not (tmp_path / "different-trace-id.json").exists()
    document = json.loads(destination.read_text(encoding="utf-8"))
    assert document["capture"]["trace_id"] == "different-trace-id"
    assert capture.output_path == str(destination)
