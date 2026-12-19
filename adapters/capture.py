#!/usr/bin/env python3
"""Opt-in, version-pinned capture for vLLM's ChatStreamProcessor / Parser.parse_delta.

Run inside the pinned current vLLM environment:

    .venv-current/bin/python adapters/capture.py --out runs/capture/read_pdf.json
    .venv-current/bin/python adapters/capture.py --concurrent-out runs/capture/concurrent
    .venv-current/bin/python adapters/capture.py --benchmark-out runs/capture/overhead.json

The module top level uses only the standard library so pure capture helpers can
be unit-tested outside a vLLM environment; vLLM is imported inside functions.

Captured files are v1 trace JSON (loadable by ``toolcall-replay inspect`` and
``toolcall-replay replay``) with an additional ``capture`` layer recording, per
step: the arguments entering ``parse_delta``, its output before serving policy
filters, and the ``ChatStreamProcessor.step`` output after filtering. None
events are preserved. Buffers are bounded per request, finalization is atomic,
and capture errors never propagate into the serving response.

Server hook (opt-in, local): set ``TOOLCALL_REPLAY_CAPTURE=1`` and optionally
``TOOLCALL_REPLAY_CAPTURE_DIR``, then call ``install_server_capture_hook()`` at
development-server startup (for example from a launcher or sitecustomize).
The hook refuses to install when the pinned file hashes do not match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

HOOK_NAME = "toolcall-replay-capture"
HOOK_VERSION = 1
PINNED_COMMIT = "a8f6a7ada58c7e1a999d4b01c9dfe496b40ae708"
PINNED_FILE_SHA256 = {
    "entrypoints/openai/chat_completion/stream_processor.py": (
        "10d6abfb6a00161be610f78fb994aea1fe9e7654efce3a1ed6a31e148d2d8fb1"
    ),
    "parser/abstract_parser.py": (
        "b7a7a6621ad525cdb8c374a8b0464d37e8270b89dd0440c0a79d50f03f8c4e63"
    ),
    "parser/parser_manager.py": (
        "e34a69cf7d9adfa282f21c85dd34b3028f4bc7d249a436ac49396f9babca3e66"
    ),
}
DEFAULT_MAX_EVENTS = 512
DEFAULT_MAX_CHARS = 2_000_000
STUB_VOCAB = {"<tool_call>": 248058, "</tool_call>": 248059}

logger = logging.getLogger("toolcall_replay.capture")


# ── Pure snapshot / assembly helpers ────────────────────────────────────────


def snapshot_delta(delta: Any) -> dict[str, Any] | None:
    """Copy a DeltaMessage-like object into plain JSON data immediately."""

    if delta is None:
        return None
    tool_calls: list[dict[str, Any]] = []
    for tool_call in getattr(delta, "tool_calls", None) or []:
        function = getattr(tool_call, "function", None)
        function_snapshot: dict[str, Any] | None = None
        if function is not None:
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", None)
            function_snapshot = {
                "name": str(name) if name is not None else None,
                "arguments": str(arguments) if arguments is not None else None,
            }
        call_id = getattr(tool_call, "id", None)
        call_type = getattr(tool_call, "type", None)
        tool_calls.append(
            {
                "index": int(getattr(tool_call, "index", 0)),
                "id": str(call_id) if call_id is not None else None,
                "type": str(call_type) if call_type is not None else None,
                "function": function_snapshot,
            }
        )
    role = getattr(delta, "role", None)
    content = getattr(delta, "content", None)
    reasoning = getattr(delta, "reasoning", None)
    return {
        "role": str(role) if role is not None else None,
        "content": str(content) if content is not None else None,
        "reasoning": str(reasoning) if reasoning is not None else None,
        "tool_calls": tool_calls,
    }


def tool_fragments_from_snapshot(
    step: int, snapshot: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    if not isinstance(snapshot, Mapping):
        return []
    events: list[dict[str, Any]] = []
    for tool_call in snapshot.get("tool_calls") or []:
        if not isinstance(tool_call, Mapping):
            continue
        event: dict[str, Any] = {"step": step, "index": int(tool_call["index"])}
        if tool_call.get("id") is not None:
            event["id"] = tool_call["id"]
        function = tool_call.get("function")
        if isinstance(function, Mapping):
            if function.get("name") is not None:
                event["name"] = function["name"]
            if function.get("arguments") is not None:
                event["arguments"] = function["arguments"]
        events.append(event)
    return events


def _assemble_snapshot_calls(
    snapshots: list[tuple[int, Mapping[str, Any] | None]],
) -> list[dict[str, Any]]:
    calls: dict[int, dict[str, Any]] = {}
    for _step, snapshot in snapshots:
        if not isinstance(snapshot, Mapping):
            continue
        for tool_call in snapshot.get("tool_calls") or []:
            if not isinstance(tool_call, Mapping):
                continue
            index = int(tool_call["index"])
            call = calls.setdefault(
                index, {"index": index, "name": None, "arguments": None}
            )
            function = tool_call.get("function")
            if not isinstance(function, Mapping):
                continue
            if function.get("name") is not None:
                call["name"] = (call["name"] or "") + function["name"]
            if function.get("arguments") is not None:
                call["arguments"] = (call["arguments"] or "") + function["arguments"]
    result: list[dict[str, Any]] = []
    for index in sorted(calls):
        call = calls[index]
        raw = call["arguments"]
        parsed = False
        value: Any = None
        error: str | None = None
        if raw is not None:
            try:
                value = json.loads(raw)
                parsed = True
            except json.JSONDecodeError as exc:
                error = f"{exc.msg} (char {exc.pos})"
        json_valid = parsed and isinstance(value, dict)
        result.append(
            {
                "index": index,
                "name": call["name"],
                "arguments": raw,
                "json_valid": json_valid,
                "value": value if json_valid else None,
                "error": None if json_valid else (error or "arguments are not a JSON object"),
            }
        )
    return result


# ── Per-request capture buffer ──────────────────────────────────────────────


@dataclass
class BufferLimits:
    max_events: int = DEFAULT_MAX_EVENTS
    max_chars: int = DEFAULT_MAX_CHARS


class RequestCapture:
    """Bounded per-request buffer with immediate snapshots and atomic output."""

    def __init__(
        self,
        *,
        trace_id: str,
        request_data: Mapping[str, Any],
        vocab: Mapping[str, int],
        parser_settings: Mapping[str, Any],
        tool_schemas: Any,
        output_dir: str | Path | None,
        choice_index: int = 0,
        mode: str = "chat_stream_processor_harness",
        tokenizer_revision: str = "stub-v1",
        limits: BufferLimits | None = None,
        vllm_info: Mapping[str, Any] | None = None,
        expected_calls: list[dict[str, Any]] | None = None,
        prompt_state_limitation: str | None = None,
        output_path: str | Path | None = None,
    ) -> None:
        self.trace_id = trace_id
        self.choice_index = choice_index
        self.mode = mode
        self.request_data = dict(request_data)
        self.vocab = dict(vocab)
        self.parser_settings = dict(parser_settings)
        self.tool_schemas = tool_schemas
        self.tokenizer_revision = tokenizer_revision
        self.limits = limits or BufferLimits()
        self.vllm_info = dict(vllm_info) if vllm_info is not None else {}
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.expected_calls = expected_calls
        self.prompt_state_limitation = prompt_state_limitation
        self._output_path_override = (
            Path(output_path) if output_path is not None else None
        )
        self.events: list[dict[str, Any]] = []
        self._char_count = 0
        self._current: dict[str, Any] | None = None
        self.overflow = False
        self.finish_reason: str | None = None
        self.completion_status = "partial"
        self.finalized = False
        self.last_error: str | None = None
        self.last_document: dict[str, Any] | None = None
        self.output_path: str | None = None
        self._lock = threading.RLock()

    def note_error(self, exc: Exception) -> None:
        self.last_error = f"{type(exc).__name__}: {exc}"

    def begin_step(
        self,
        delta_text: Any,
        delta_token_ids: Any,
        finish_reason: Any,
        prompt_token_ids: Any,
    ) -> dict[str, Any] | None:
        with self._lock:
            if self.finalized or self.overflow:
                self._current = None
                return None
            text = str(delta_text) if delta_text is not None else ""
            ids = [int(token_id) for token_id in (delta_token_ids or [])]
            cost = len(text) + len(ids) * 8
            if (
                len(self.events) >= self.limits.max_events
                or self._char_count + cost > self.limits.max_chars
            ):
                self.overflow = True
                self.completion_status = "overflow"
                self._current = None
                return None
            record = {
                "ordinal": len(self.events) + 1,
                "delta_text": text,
                "delta_token_ids": ids,
                "finish_reason": finish_reason,
                "prompt_token_ids": (
                    list(prompt_token_ids)
                    if prompt_token_ids is not None
                    else None
                ),
                "parse_delta_input": None,
                "parse_delta_output": None,
                "step_output": None,
            }
            self._char_count += cost
            self._current = record
            return record

    def record_parse_input(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> None:
        with self._lock:
            record = self._current
            if record is None:
                return

            def pick(name: str, index: int, default: Any = None) -> Any:
                if name in kwargs:
                    return kwargs[name]
                if len(args) > index:
                    return args[index]
                return default

            delta_text = pick("delta_text", 0, "")
            delta_token_ids = pick("delta_token_ids", 1, [])
            prompt_token_ids = pick("prompt_token_ids", 3, None)
            finished = pick("finished", 4, False)
            record["parse_delta_input"] = {
                "delta_text": str(delta_text) if delta_text is not None else "",
                "delta_token_ids": [
                    int(token_id) for token_id in (delta_token_ids or [])
                ],
                "prompt_token_ids": (
                    list(prompt_token_ids)
                    if prompt_token_ids is not None
                    else None
                ),
                "finished": bool(finished),
            }

    def record_parse_output(self, output: Any) -> None:
        with self._lock:
            record = self._current
            if record is None:
                return
            record["parse_delta_output"] = snapshot_delta(output)

    def record_parse_error(self, exc: Exception) -> None:
        with self._lock:
            record = self._current
            if record is None:
                return
            record["parse_delta_output"] = None
            record["parse_error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }

    def record_step_exception(self, exc: Exception) -> None:
        with self._lock:
            if self._current is not None:
                self.events.append(self._current)
                self._current = None
            self.completion_status = "error"
            self.last_error = f"step raised {type(exc).__name__}: {exc}"

    def end_step(self, step_result: Any, fallback_finish_reason: Any) -> None:
        with self._lock:
            record = self._current
            finish_reason = getattr(step_result, "finish_reason", fallback_finish_reason)
            if record is not None:
                record["step_output"] = {
                    "delta": snapshot_delta(getattr(step_result, "delta", None)),
                    "finish_reason": finish_reason,
                }
                self.events.append(record)
            self._current = None
            if finish_reason is not None:
                self.finish_reason = str(finish_reason)
                if not self.overflow:
                    self.completion_status = "completed"
            elif self.overflow:
                self.completion_status = "overflow"

    def cancel(self, reason: str | None = None) -> None:
        with self._lock:
            if self.finish_reason is None:
                self.completion_status = "cancelled"
            if reason:
                self.last_error = reason

    def build_document(
        self, completion_status: str | None = None
    ) -> dict[str, Any]:
        with self._lock:
            status = completion_status or self.completion_status
            if status == "completed" and self.finish_reason is None:
                status = "partial"
            events = [json.loads(json.dumps(event)) for event in self.events]
            chunks: list[dict[str, Any]] = []
            for index, event in enumerate(events):
                chunk: dict[str, Any] = {
                    "text": event["delta_text"],
                    "ids": list(event["delta_token_ids"]),
                }
                is_last = index == len(events) - 1
                if status == "completed" and (
                    event.get("finish_reason") is not None or is_last
                ):
                    chunk["finished"] = True
                chunks.append(chunk)
            observed: list[dict[str, Any]] = []
            for event in events:
                observed.extend(
                    tool_fragments_from_snapshot(
                        event["ordinal"], event.get("parse_delta_output")
                    )
                )
            parser_calls = _assemble_snapshot_calls(
                [(event["ordinal"], event.get("parse_delta_output")) for event in events]
            )
            client_calls = _assemble_snapshot_calls(
                [
                    (
                        event["ordinal"],
                        (event.get("step_output") or {}).get("delta")
                        if isinstance(event.get("step_output"), Mapping)
                        else None,
                    )
                    for event in events
                ]
            )
            expected = self.expected_calls
            if expected is None and parser_calls and all(
                call["name"] is not None and call["json_valid"]
                for call in parser_calls
            ):
                expected = [
                    {
                        "index": call["index"],
                        "name": call["name"],
                        "arguments": call["value"],
                    }
                    for call in parser_calls
                ]
            prompt_values = [
                event["prompt_token_ids"]
                for event in events
                if event.get("prompt_token_ids") is not None
            ]
            if prompt_values:
                prompt_state = {
                    "prompt_token_ids": list(prompt_values[0]),
                    "available": True,
                    "limitation": self.prompt_state_limitation
                    or (
                        "only delta prompt_token_ids passed to parse_delta are "
                        "recorded; prompt template state may be incomplete"
                    ),
                }
            else:
                prompt_state = {
                    "prompt_token_ids": None,
                    "available": False,
                    "limitation": self.prompt_state_limitation
                    or "prompt state was not supplied to the capture hook",
                }
            limitations = []
            if self.prompt_state_limitation:
                limitations.append(self.prompt_state_limitation)
            if status == "overflow":
                limitations.append(
                    "capture buffer overflowed; the trace is incomplete"
                )
            if status == "cancelled":
                limitations.append("stream was cancelled before a finish event")
            if status == "error":
                limitations.append("parser or step raised an exception")
            capture_meta: dict[str, Any] = {
                "schema_version": 1,
                "mode": self.mode,
                "trace_id": self.trace_id,
                "choice_index": self.choice_index,
                "completion_status": status,
                "finish_reason": self.finish_reason,
                "overflow": bool(self.overflow or status == "overflow"),
                "model": self.request_data.get("model"),
                "tokenizer": {
                    "kind": "stub",
                    "revision": self.tokenizer_revision,
                    "vocab": dict(self.vocab),
                    "vocab_size": len(self.vocab),
                },
                "parser_settings": dict(self.parser_settings),
                "tool_schemas": self.tool_schemas,
                "prompt_state": prompt_state,
                "events": events,
                "final": {
                    "parser_calls": parser_calls,
                    "client_calls": client_calls,
                    "finish_reason": self.finish_reason,
                },
                "filtering": {
                    "parser_call_count": len(parser_calls),
                    "client_call_count": len(client_calls),
                    "policy_filtered": parser_calls != client_calls,
                },
                "vllm": self.vllm_info,
                "hook": {
                    "name": HOOK_NAME,
                    "version": HOOK_VERSION,
                    "pinned_commit": PINNED_COMMIT,
                    "ordinal_base": 1,
                },
                "buffer": {
                    "max_events": self.limits.max_events,
                    "max_chars": self.limits.max_chars,
                    "captured_events": len(events),
                    "captured_text_chars": self._char_count,
                },
                "limitations": limitations,
                "last_error": self.last_error,
            }
            return {
                "schema_version": 1,
                "source": f"captured via {self.mode} (trace {self.trace_id})",
                "kind": "recorded",
                "engine": {
                    "name": "vllm",
                    "reported_version": (
                        self.vllm_info.get("vllm_version") or "unknown"
                    ),
                    "parser": self.parser_settings.get("tool_parser", "qwen3_coder"),
                },
                "tokenizer": {"kind": "stub", "vocab": dict(self.vocab)},
                "request": self.request_data,
                "chunks": chunks,
                "observed": observed,
                "expected": expected,
                "capture": capture_meta,
            }

    def finalize(
        self,
        *,
        status: str | None = None,
        output_dir: str | Path | None = None,
        output_path: str | Path | None = None,
    ) -> dict[str, Any] | None:
        try:
            if self.finalized:
                return self.last_document
            document = self.build_document(status)
            self.last_document = document
            self.finalized = True
            chosen = (
                Path(output_path)
                if output_path is not None
                else self._output_path_override
            )
            if chosen is not None:
                target = chosen
                target_dir = chosen.parent
            else:
                target_dir = (
                    Path(output_dir)
                    if output_dir is not None
                    else self.output_dir
                )
                target = None
            if target_dir is not None:
                target_dir.mkdir(parents=True, exist_ok=True)
                if target is None:
                    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", self.trace_id) or "trace"
                    target = target_dir / f"{safe}.json"
                text = json.dumps(document, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
                fd, tmp_path = tempfile.mkstemp(
                    dir=str(target_dir), prefix=".capture-", suffix=".tmp"
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        handle.write(text)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp_path, target)
                except Exception:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise
                self.output_path = str(target)
            return document
        except Exception as exc:
            self.note_error(exc)
            self.finalized = True
            return None


class CaptureManager:
    """Per-request capture registry; capture failures never reach the caller."""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        *,
        limits: BufferLimits | None = None,
        vllm_info: Mapping[str, Any] | None = None,
        write_files: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.limits = limits or BufferLimits()
        self.vllm_info = dict(vllm_info) if vllm_info is not None else {}
        self.write_files = write_files
        self._captures: dict[int, RequestCapture] = {}
        self._restore: list[tuple[Any, str, Any]] = []
        self._lock = threading.RLock()
        self.errors: list[str] = []

    def attach(
        self,
        processor: Any,
        *,
        trace_id: str | None = None,
        choice_index: int = 0,
        mode: str = "chat_stream_processor_harness",
        request_data: Mapping[str, Any] | None = None,
        tokenizer_vocab: Mapping[str, int] | None = None,
        parser_settings: Mapping[str, Any] | None = None,
        tool_schemas: Any = None,
        tokenizer_revision: str = "stub-v1",
        expected_calls: list[dict[str, Any]] | None = None,
        prompt_state_limitation: str | None = None,
        orig_step: Callable[..., Any] | None = None,
        output_path: str | Path | None = None,
    ) -> RequestCapture:
        parser = getattr(processor, "parser", None)
        request_obj = getattr(processor, "request", None)
        if request_data is None:
            if hasattr(request_obj, "model_dump"):
                dumped = request_obj.model_dump(mode="json", exclude_none=True)
                request_data = {
                    key: dumped[key]
                    for key in ("model", "messages", "tools", "tool_choice")
                    if key in dumped
                }
            elif isinstance(request_obj, Mapping):
                request_data = {
                    key: request_obj[key]
                    for key in ("model", "messages", "tools", "tool_choice")
                    if key in request_obj
                }
            else:
                request_data = {}
        if tokenizer_vocab is None:
            tokenizer = getattr(parser, "model_tokenizer", None) or getattr(
                parser, "tokenizer", None
            )
            try:
                tokenizer_vocab = (
                    dict(tokenizer.get_vocab()) if tokenizer is not None else {}
                )
            except Exception:
                tokenizer_vocab = {}
        if tool_schemas is None:
            tool_schemas = list(request_data.get("tools") or [])
        if parser_settings is None:
            parser_settings = {
                "tool_parser": "qwen3_coder",
                "enable_auto_tools": True,
                "thinking": bool(getattr(parser, "thinking_enabled", False)),
                "parser_class": (
                    f"{type(parser).__module__}.{type(parser).__qualname__}"
                    if parser is not None
                    else None
                ),
                "engine_interface": "Parser.parse_delta",
            }
        resolved_trace_id = trace_id or uuid.uuid4().hex[:16]
        capture = RequestCapture(
            trace_id=resolved_trace_id,
            request_data=request_data,
            vocab=tokenizer_vocab,
            parser_settings=parser_settings,
            tool_schemas=tool_schemas,
            output_dir=self.output_dir,
            choice_index=choice_index,
            mode=mode,
            tokenizer_revision=tokenizer_revision,
            limits=self.limits,
            vllm_info=self.vllm_info,
            expected_calls=expected_calls,
            prompt_state_limitation=prompt_state_limitation,
            output_path=output_path,
        )
        with self._lock:
            self._captures[id(processor)] = capture
        bound_orig_step = orig_step if orig_step is not None else processor.step
        orig_parse = getattr(parser, "parse_delta", None) if parser is not None else None
        self._restore.append((processor, "step", processor.step))
        if parser is not None and orig_parse is not None:
            self._restore.append((parser, "parse_delta", orig_parse))

        def wrapped_step(
            delta_text: Any,
            delta_token_ids: Any,
            finish_reason: Any,
            prompt_token_ids: Any,
        ) -> Any:
            try:
                capture.begin_step(
                    delta_text, delta_token_ids, finish_reason, prompt_token_ids
                )
            except Exception as exc:
                capture.note_error(exc)
            try:
                step_result = bound_orig_step(
                    delta_text, delta_token_ids, finish_reason, prompt_token_ids
                )
            except Exception as exc:
                try:
                    capture.record_step_exception(exc)
                    self._finalize(capture, status="error")
                except Exception as cap_exc:
                    capture.note_error(cap_exc)
                raise
            try:
                capture.end_step(step_result, finish_reason)
                if capture.finish_reason is not None or capture.overflow:
                    self._finalize(
                        capture,
                        status="overflow"
                        if capture.overflow and capture.finish_reason is None
                        else None,
                    )
            except Exception as exc:
                capture.note_error(exc)
            return step_result

        if parser is not None and orig_parse is not None:

            def wrapped_parse(*args: Any, **kwargs: Any) -> Any:
                try:
                    capture.record_parse_input(args, kwargs)
                except Exception as exc:
                    capture.note_error(exc)
                try:
                    output = orig_parse(*args, **kwargs)
                except Exception as exc:
                    try:
                        capture.record_parse_error(exc)
                    except Exception as cap_exc:
                        capture.note_error(cap_exc)
                    raise
                try:
                    capture.record_parse_output(output)
                except Exception as exc:
                    capture.note_error(exc)
                return output

            parser.parse_delta = wrapped_parse

        processor.step = wrapped_step
        return capture

    def _finalize(
        self, capture: RequestCapture, *, status: str | None = None
    ) -> dict[str, Any] | None:
        with self._lock:
            for key, existing in list(self._captures.items()):
                if existing is capture:
                    self._captures.pop(key, None)
        try:
            document = capture.finalize(
                status=status,
                output_dir=self.output_dir if self.write_files else None,
            )
            if capture.last_error:
                self.errors.append(capture.last_error)
            return document
        except Exception as exc:
            capture.note_error(exc)
            self.errors.append(capture.last_error or str(exc))
            return None

    def finalize_by_trace_id(
        self, trace_id: str, *, status: str | None = None
    ) -> dict[str, Any] | None:
        with self._lock:
            for capture in list(self._captures.values()):
                if capture.trace_id == trace_id:
                    if status == "cancelled":
                        capture.cancel()
                    return self._finalize(capture, status=status)
        return None

    def cancel(self, trace_id: str, reason: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            for capture in list(self._captures.values()):
                if capture.trace_id == trace_id:
                    capture.cancel(reason)
                    return self._finalize(capture, status="cancelled")
        return None

    def finalize_all(self, *, status: str = "partial") -> list[dict[str, Any]]:
        documents: list[dict[str, Any]] = []
        with self._lock:
            captures = list(self._captures.values())
        for capture in captures:
            document = self._finalize(capture, status=status)
            if document is not None:
                documents.append(document)
        return documents

    def restore(self) -> None:
        for obj, attribute, original in reversed(self._restore):
            try:
                setattr(obj, attribute, original)
            except Exception:
                pass
        self._restore.clear()


# ── vLLM version pin and metadata ───────────────────────────────────────────


def check_version_pin() -> dict[str, Any]:
    try:
        import vllm

        package_dir = Path(vllm.__file__).resolve().parent
    except Exception as exc:
        return {
            "ok": False,
            "pinned_commit": PINNED_COMMIT,
            "error": f"{type(exc).__name__}: {exc}",
            "files": {},
        }
    files: dict[str, Any] = {}
    ok = True
    for relative, expected in PINNED_FILE_SHA256.items():
        candidate = package_dir / relative
        try:
            actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
        except OSError as exc:
            actual = None
            files[relative] = {
                "expected": expected,
                "actual": None,
                "ok": False,
                "error": str(exc),
            }
            ok = False
            continue
        file_ok = actual == expected
        if not file_ok:
            ok = False
        files[relative] = {"expected": expected, "actual": actual, "ok": file_ok}
    return {"ok": ok, "pinned_commit": PINNED_COMMIT, "files": files}


def _vllm_commit(vllm_module: Any) -> str | None:
    try:
        package_file = Path(vllm_module.__file__).resolve()
        repo_root = package_file.parent.parent
        import subprocess

        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    try:
        from importlib.metadata import distribution

        raw = distribution("vllm").read_text("direct_url.json")
        data = json.loads(raw) if raw else {}
        vcs = data.get("vcs_info") if isinstance(data, dict) else None
        if isinstance(vcs, dict) and isinstance(vcs.get("commit_id"), str):
            return vcs["commit_id"]
    except Exception:
        pass
    return None


def vllm_info() -> dict[str, Any]:
    try:
        import vllm
        from importlib.metadata import version as dist_version

        distribution_version = dist_version("vllm")
    except Exception as exc:
        return {"pin_ok": False, "error": f"{type(exc).__name__}: {exc}"}
    pin = check_version_pin()
    return {
        "vllm_version": getattr(vllm, "__version__", None),
        "vllm_distribution_version": distribution_version,
        "vllm_commit": _vllm_commit(vllm),
        "pin_ok": pin["ok"],
        "pinned_commit": PINNED_COMMIT,
        "pinned_files": pin["files"],
    }


# ── Server hook (opt-in, class-level) ───────────────────────────────────────

_SERVER_HOOK_STATE: dict[str, Any] = {}


def capture_enabled(env: Mapping[str, str] | None = None) -> bool:
    environ = os.environ if env is None else env
    return environ.get("TOOLCALL_REPLAY_CAPTURE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def install_server_capture_hook(
    *,
    manager: CaptureManager | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Opt-in class-level hook for a development server (pinned checkout only)."""

    environ = os.environ if env is None else env
    if not capture_enabled(environ):
        return False
    pin = check_version_pin()
    if not pin["ok"]:
        logger.warning(
            "toolcall-replay capture: pinned file hashes do not match %s; hook disabled",
            PINNED_COMMIT,
        )
        return False
    if _SERVER_HOOK_STATE.get("installed"):
        return True
    try:
        from vllm.entrypoints.openai.chat_completion.stream_processor import (
            ChatStreamProcessor,
        )
    except Exception as exc:
        logger.warning("toolcall-replay capture: import failed: %s", exc)
        return False
    if manager is None:
        output_dir = environ.get("TOOLCALL_REPLAY_CAPTURE_DIR")
        manager = CaptureManager(
            output_dir,
            limits=BufferLimits(
                max_events=int(
                    environ.get("TOOLCALL_REPLAY_CAPTURE_MAX_EVENTS", DEFAULT_MAX_EVENTS)
                ),
                max_chars=int(
                    environ.get("TOOLCALL_REPLAY_CAPTURE_MAX_CHARS", DEFAULT_MAX_CHARS)
                ),
            ),
            vllm_info=vllm_info(),
            write_files=bool(output_dir),
        )
    elif not manager.vllm_info:
        manager.vllm_info = vllm_info()
    original_step = ChatStreamProcessor.step

    def class_step(
        self: Any,
        delta_text: Any,
        delta_token_ids: Any,
        finish_reason: Any,
        prompt_token_ids: Any,
    ) -> Any:
        attached = True
        try:
            if id(self) not in manager._captures and not getattr(
                self, "_toolcall_replay_capture_done", False
            ):
                manager.attach(
                    self,
                    mode="server_hook",
                    orig_step=original_step.__get__(self, type(self)),
                )
        except Exception as exc:
            attached = False
            logger.warning("toolcall-replay capture attach failed: %s", exc)
        if not attached:
            return original_step(
                self, delta_text, delta_token_ids, finish_reason, prompt_token_ids
            )
        return self.step(
            delta_text, delta_token_ids, finish_reason, prompt_token_ids
        )

    ChatStreamProcessor.step = class_step
    _SERVER_HOOK_STATE.update(
        {
            "installed": True,
            "manager": manager,
            "original": original_step,
            "class": ChatStreamProcessor,
        }
    )
    return True


def uninstall_server_capture_hook() -> None:
    state = _SERVER_HOOK_STATE
    if not state.get("installed"):
        return
    try:
        state["class"].step = state["original"]
    except Exception:
        pass
    state.clear()


# ── Synthetic harness cases ─────────────────────────────────────────────────

SYNTHETIC_CASES: dict[str, dict[str, Any]] = {
    "read_pdf": {
        "request": {
            "model": "synthetic-model",
            "messages": [],
            "tool_choice": "auto",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_pdf",
                        "parameters": {
                            "type": "object",
                            "properties": {"page": {"type": "integer"}},
                            "required": ["page"],
                        },
                    },
                }
            ],
        },
        "chunks": [
            {"text": "\n\n<tool_call>", "ids": [271, 248058]},
            {
                "text": "\n<function=read_pdf>\n<",
                "ids": [198, 27, 1628, 86779, 38623, 29, 198, 27],
            },
            {
                "text": "parameter=page>\n1\n</",
                "ids": [15704, 28, 2799, 29, 198, 16, 198, 510],
            },
            {
                "text": "parameter>\n</function>\n</tool_call>",
                "ids": [15704, 29, 198, 510, 1628, 29, 198, 248059],
            },
            {"text": "", "ids": [248046], "finished": True},
        ],
    },
    "read_note": {
        "request": {
            "model": "synthetic-model",
            "messages": [],
            "tool_choice": "auto",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_note",
                        "parameters": {
                            "type": "object",
                            "properties": {"note_id": {"type": "integer"}},
                            "required": ["note_id"],
                        },
                    },
                }
            ],
        },
        "chunks": [
            {"text": "\n\n<tool_call>", "ids": [271, 248058]},
            {
                "text": "\n<function=read_note>\n<",
                "ids": [198, 27, 1628, 86779, 38623, 29, 198, 27],
            },
            {
                "text": "parameter=note_id>\n7\n</",
                "ids": [15704, 28, 2799, 29, 198, 16, 198, 510],
            },
            {
                "text": "parameter>\n</function>\n</tool_call>",
                "ids": [15704, 29, 198, 510, 1628, 29, 198, 248059],
            },
            {"text": "", "ids": [248046], "finished": True},
        ],
    },
}

PROMPT_LIMITATION = (
    "synthetic harness passes prompt_token_ids=[]; prompt template tokens are "
    "not captured"
)


class _StubTokenizer:
    def __init__(self, vocab: Mapping[str, int]) -> None:
        self._vocab = dict(vocab)
        self._id_to_text = {token_id: text for text, token_id in vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, token_ids: list[int]) -> str:
        return "".join(
            self._id_to_text.get(
                token_id, chr(token_id) if token_id < 128 else f"<{token_id}>"
            )
            for token_id in token_ids
        )

    def encode(self, text: str) -> list[int]:
        return [1, 2, 3]

    @property
    def all_special_tokens(self) -> list[str]:
        return list(self._vocab)

    @property
    def all_special_ids(self) -> list[int]:
        return list(self._vocab.values())


def _build_processor(case_name: str) -> tuple[Any, dict[str, Any]]:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.chat_completion.stream_processor import (
        ChatStreamProcessor,
    )
    from vllm.parser.parser_manager import ParserManager

    case = SYNTHETIC_CASES[case_name]
    request = ChatCompletionRequest.model_validate(case["request"])
    tokenizer = _StubTokenizer(STUB_VOCAB)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen3_coder",
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    if parser_cls is None:
        raise RuntimeError("ParserManager.get_parser returned None for qwen3_coder")
    parser = parser_cls(
        tokenizer,
        tools=request.tools,
        chat_template_kwargs={"enable_thinking": False},
    )
    processor = ChatStreamProcessor(
        request,
        parser,
        enable_auto_tools=True,
        parser_cls=parser_cls,
    )
    return processor, case


def _drive_processor(
    processor: Any,
    chunks: list[dict[str, Any]],
    *,
    barrier: threading.Barrier | None = None,
) -> list[Any]:
    results = []
    for chunk in chunks:
        if barrier is not None:
            barrier.wait(timeout=30)
        finish_reason = "tool_calls" if chunk.get("finished") else None
        step = processor.step(
            chunk["text"], list(chunk["ids"]), finish_reason, []
        )
        results.append(step)
    return results


def _require_pin() -> dict[str, Any]:
    pin = check_version_pin()
    if not pin["ok"]:
        raise RuntimeError(
            "capture harness is pinned to vLLM commit "
            f"{PINNED_COMMIT}, but file hashes do not match: {pin}"
        )
    return pin


def record_case(
    case_name: str,
    out_path: str | Path,
    *,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Drive a real ChatStreamProcessor once and write a captured trace."""

    pin = _require_pin()
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    processor, case = _build_processor(case_name)
    resolved_trace_id = trace_id or destination.stem
    manager = CaptureManager(
        destination.parent,
        vllm_info=vllm_info(),
        write_files=True,
    )
    capture = manager.attach(
        processor,
        trace_id=resolved_trace_id,
        mode="chat_stream_processor_harness",
        request_data=case["request"],
        tokenizer_vocab=STUB_VOCAB,
        parser_settings={
            "tool_parser": "qwen3_coder",
            "enable_auto_tools": True,
            "thinking": False,
            "engine_interface": "Parser.parse_delta",
        },
        tool_schemas=case["request"]["tools"],
        tokenizer_revision="stub-v1",
        prompt_state_limitation=PROMPT_LIMITATION,
        output_path=destination,
    )
    _drive_processor(processor, case["chunks"])
    if not capture.finalized:
        manager.finalize_all(status="partial")
    if capture.last_error:
        raise RuntimeError(f"capture failed: {capture.last_error}")
    if not destination.exists():
        raise RuntimeError("capture did not write the trace file")
    document = json.loads(destination.read_text(encoding="utf-8"))
    meta = document["capture"]
    return {
        "out": str(destination),
        "trace_id": resolved_trace_id,
        "case": case_name,
        "pin_ok": pin["ok"],
        "pinned_commit": PINNED_COMMIT,
        "completion_status": meta["completion_status"],
        "parser_calls": meta["final"]["parser_calls"],
        "client_calls": meta["final"]["client_calls"],
        "policy_filtered": meta["filtering"]["policy_filtered"],
        "event_count": len(meta["events"]),
        "none_events": sum(
            1 for event in meta["events"] if event["parse_delta_output"] is None
        ),
        "bytes": destination.stat().st_size,
    }


def run_concurrent_isolation_probe(out_dir: str | Path) -> dict[str, Any]:
    """Two concurrent synthetic requests with distinct tools must not cross events."""

    pin = _require_pin()
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manager = CaptureManager(directory, vllm_info=vllm_info(), write_files=True)
    cases = [("read_pdf", "req-read-pdf"), ("read_note", "req-read-note")]
    processors = []
    captures = {}
    for case_name, trace_id in cases:
        processor, case = _build_processor(case_name)
        capture = manager.attach(
            processor,
            trace_id=trace_id,
            mode="concurrent_isolation_probe",
            request_data=case["request"],
            tokenizer_vocab=STUB_VOCAB,
            parser_settings={
                "tool_parser": "qwen3_coder",
                "enable_auto_tools": True,
                "thinking": False,
                "engine_interface": "Parser.parse_delta",
            },
            tool_schemas=case["request"]["tools"],
            tokenizer_revision="stub-v1",
            prompt_state_limitation=PROMPT_LIMITATION,
        )
        processors.append((processor, case))
        captures[trace_id] = capture
    barrier = threading.Barrier(len(processors))
    errors: list[Exception] = []

    def run_one(processor: Any, chunks: list[dict[str, Any]]) -> None:
        try:
            _drive_processor(processor, chunks, barrier=barrier)
        except Exception as exc:  # pragma: no cover - surfaced in report
            errors.append(exc)

    threads = [
        threading.Thread(target=run_one, args=(processor, case["chunks"]))
        for processor, case in processors
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise RuntimeError(f"concurrent probe failed: {errors[0]}")
    summary_captures = []
    crossed = False
    expected_names = {"req-read-pdf": "read_pdf", "req-read-note": "read_note"}
    for trace_id, _expected_name in expected_names.items():
        capture = captures[trace_id]
        document = capture.last_document
        if document is None or not capture.output_path:
            raise RuntimeError(
                f"capture for {trace_id} was not finalized: {capture.last_error}"
            )
        names: set[str] = set()
        for event in document["capture"]["events"]:
            snapshot = event.get("parse_delta_output")
            if isinstance(snapshot, dict):
                for tool_call in snapshot.get("tool_calls") or []:
                    function = tool_call.get("function") or {}
                    if function.get("name"):
                        names.add(function["name"])
        for call in document["capture"]["final"]["parser_calls"]:
            if call.get("name"):
                names.add(call["name"])
        foreign = names - {expected_names[trace_id]}
        if foreign:
            crossed = True
        summary_captures.append(
            {
                "trace_id": trace_id,
                "path": capture.output_path,
                "tool_names": sorted(names),
                "foreign_tool_names": sorted(foreign),
                "parser_calls": document["capture"]["final"]["parser_calls"],
                "client_calls": document["capture"]["final"]["client_calls"],
                "completion_status": document["capture"]["completion_status"],
            }
        )
    return {
        "pin_ok": pin["ok"],
        "isolation_ok": not crossed,
        "crossed_events": crossed,
        "captures": summary_captures,
    }


def _snapshot_step_outputs(processor: Any, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    outputs = []
    for step in _drive_processor(processor, chunks):
        outputs.append(
            {
                "delta": snapshot_delta(step.delta),
                "finish_reason": step.finish_reason,
            }
        )
    return outputs


def _normalized_step_outputs(outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip generated tool call ids so two fresh runs can be compared."""

    normalized = json.loads(json.dumps(outputs))
    for output in normalized:
        delta = output.get("delta")
        if isinstance(delta, dict):
            for tool_call in delta.get("tool_calls") or []:
                tool_call["id"] = None
                tool_call["type"] = None
    return normalized


def run_server_hook_probe(out_dir: str | Path) -> dict[str, Any]:
    """Exercise the class-level server hook on the real ChatStreamProcessor."""

    pin = _require_pin()
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    env_keys = ("TOOLCALL_REPLAY_CAPTURE", "TOOLCALL_REPLAY_CAPTURE_DIR")
    previous_env = {key: os.environ.get(key) for key in env_keys}
    os.environ["TOOLCALL_REPLAY_CAPTURE"] = "1"
    os.environ["TOOLCALL_REPLAY_CAPTURE_DIR"] = str(directory)
    try:
        manager = CaptureManager(directory, vllm_info=vllm_info(), write_files=True)
        installed = install_server_capture_hook(manager=manager)
        if not installed:
            raise RuntimeError("server capture hook refused to install")
        for case_name in ("read_pdf", "read_note"):
            processor, case = _build_processor(case_name)
            _drive_processor(processor, case["chunks"])
        files_after = sorted(path.name for path in directory.glob("*.json"))
        docs = [json.loads((directory / name).read_text(encoding="utf-8")) for name in files_after]
        tools_by_file: dict[str, list[str]] = {}
        for name, document in zip(files_after, docs):
            names: set[str] = set()
            for event in document["capture"]["events"]:
                snapshot = event.get("parse_delta_output")
                if isinstance(snapshot, dict):
                    for tool_call in snapshot.get("tool_calls") or []:
                        function = tool_call.get("function") or {}
                        if function.get("name"):
                            names.add(function["name"])
            tools_by_file[name] = sorted(names)
        uninstall_server_capture_hook()
        processor, case = _build_processor("read_pdf")
        _drive_processor(processor, case["chunks"])
        files_post_uninstall = sorted(path.name for path in directory.glob("*.json"))

        baseline_processor, base_case = _build_processor("read_pdf")
        baseline_outputs = _snapshot_step_outputs(baseline_processor, base_case["chunks"])
        blocker = directory / "not-a-directory"
        blocker.write_text("blocked capture sink", encoding="utf-8")
        failing_manager = CaptureManager(blocker, vllm_info=vllm_info(), write_files=True)
        installed_failing = install_server_capture_hook(manager=failing_manager)
        processor, case = _build_processor("read_pdf")
        hooked_outputs = _snapshot_step_outputs(processor, case["chunks"])
        uninstall_server_capture_hook()

        tools_signature = sorted(tuple(names) for names in tools_by_file.values())
        return {
            "pin_ok": pin["ok"],
            "hook_installed": installed,
            "captured_files": files_after,
            "tools_by_file": tools_by_file,
            "tools_signature": [list(item) for item in tools_signature],
            "server_hook_modes": sorted({document["capture"]["mode"] for document in docs}),
            "completion_statuses": sorted(
                {document["capture"]["completion_status"] for document in docs}
            ),
            "post_uninstall_added_files": len(files_post_uninstall) - len(files_after),
            "capture_failure_hook_installed": installed_failing,
            "capture_failure_preserved_response": (
                _normalized_step_outputs(hooked_outputs)
                == _normalized_step_outputs(baseline_outputs)
            ),
            "capture_failure_recorded": bool(failing_manager.errors),
            "capture_failure_errors": list(failing_manager.errors),
            "vllm_commit": vllm_info().get("vllm_commit"),
        }
    finally:
        uninstall_server_capture_hook()
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def benchmark_capture(
    *,
    iterations: int = 50,
    case_name: str = "read_pdf",
) -> dict[str, Any]:
    """Measure capture overhead with the hook enabled and disabled."""

    _require_pin()
    chunks = SYNTHETIC_CASES[case_name]["chunks"]
    warmups = 2

    def run_once(manager: CaptureManager | None, index: int) -> None:
        processor, case = _build_processor(case_name)
        if manager is not None:
            manager.attach(
                processor,
                trace_id=f"bench-{index}",
                mode="benchmark",
                request_data=case["request"],
                tokenizer_vocab=STUB_VOCAB,
                parser_settings={
                    "tool_parser": "qwen3_coder",
                    "enable_auto_tools": True,
                    "thinking": False,
                    "engine_interface": "Parser.parse_delta",
                },
                tool_schemas=case["request"]["tools"],
                tokenizer_revision="stub-v1",
                prompt_state_limitation=PROMPT_LIMITATION,
            )
        _drive_processor(processor, chunks)

    with tempfile.TemporaryDirectory(prefix="toolcall-capture-bench-") as tmp:
        for index in range(warmups):
            run_once(None, index)
        info = vllm_info()
        manager = CaptureManager(Path(tmp), vllm_info=info, write_files=True)
        for index in range(warmups):
            run_once(manager, index)
        start = time.perf_counter()
        for index in range(iterations):
            run_once(None, index)
        without_seconds = time.perf_counter() - start
        start = time.perf_counter()
        for index in range(iterations):
            run_once(manager, index)
        with_seconds = time.perf_counter() - start
        files = list(Path(tmp).glob("bench-*.json"))
        captured_bytes = sum(path.stat().st_size for path in files)
        captured_files = len(files)

    per_run_without_ms = without_seconds / iterations * 1000.0
    per_run_with_ms = with_seconds / iterations * 1000.0
    overhead_ms = per_run_with_ms - per_run_without_ms
    overhead_percent = (
        overhead_ms / per_run_without_ms * 100.0 if per_run_without_ms > 0 else 0.0
    )
    return {
        "schema_version": 1,
        "case": case_name,
        "iterations": iterations,
        "warmups": warmups,
        "chunks_per_run": len(chunks),
        "with_capture": {
            "total_seconds": round(with_seconds, 6),
            "per_run_ms": round(per_run_with_ms, 4),
            "per_chunk_ms": round(per_run_with_ms / len(chunks), 4),
        },
        "without_capture": {
            "total_seconds": round(without_seconds, 6),
            "per_run_ms": round(per_run_without_ms, 4),
            "per_chunk_ms": round(per_run_without_ms / len(chunks), 4),
        },
        "overhead_ms_per_run": round(overhead_ms, 4),
        "overhead_percent": round(overhead_percent, 2),
        "captured_files": captured_files,
        "captured_bytes": captured_bytes,
        "captured_bytes_per_run": round(
            captured_bytes / captured_files, 1
        )
        if captured_files
        else 0.0,
        "scope": (
            "single-process CPU-only synthetic harness on the pinned current "
            "checkout; excludes model inference, tokenization and network"
        ),
        "recommendation": (
            "Keep capture opt-in for local debugging: measured overhead is "
            f"{round(overhead_percent, 2)}% ({round(overhead_ms, 3)} ms/run) on this "
            "synthetic workload. Re-measure on the target serving workload before "
            "enabling it in any shared environment."
        ),
        "vllm": {
            "vllm_version": info.get("vllm_version"),
            "vllm_distribution_version": info.get("vllm_distribution_version"),
            "vllm_commit": info.get("vllm_commit"),
            "pin_ok": info.get("pin_ok"),
        },
    }


def _write_json_atomic(path: str | Path, data: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    fd, tmp_path = tempfile.mkstemp(
        dir=str(destination.parent), prefix=".capture-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, destination)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Record a fresh trace from a real ChatStreamProcessor (opt-in, local)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", help="write a single captured trace JSON to this path")
    group.add_argument(
        "--concurrent-out",
        help="run two concurrent synthetic requests with distinct tools and write both traces to this directory",
    )
    group.add_argument(
        "--benchmark-out",
        help="measure capture overhead and write the measurements to this JSON path",
    )
    group.add_argument(
        "--hook-probe-out",
        help="exercise the opt-in class-level server hook on the real ChatStreamProcessor and write probe traces to this directory",
    )
    parser.add_argument(
        "--case",
        choices=sorted(SYNTHETIC_CASES),
        default="read_pdf",
        help="synthetic harness case for --out or --benchmark-out (default: read_pdf)",
    )
    parser.add_argument("--trace-id", help="optional trace id for --out")
    parser.add_argument(
        "--iterations",
        type=int,
        default=50,
        help="iterations for --benchmark-out (default: 50)",
    )
    args = parser.parse_args(argv)
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    try:
        if args.out:
            summary = record_case(args.case, args.out, trace_id=args.trace_id)
        elif args.concurrent_out:
            summary = run_concurrent_isolation_probe(args.concurrent_out)
        elif args.hook_probe_out:
            summary = run_server_hook_probe(args.hook_probe_out)
        else:
            if args.iterations < 1:
                raise ValueError("iterations must be positive")
            summary = benchmark_capture(
                iterations=args.iterations, case_name=args.case
            )
            _write_json_atomic(args.benchmark_out, summary)
        real_stdout.write(json.dumps(summary, ensure_ascii=True) + "\n")
        real_stdout.flush()
        return 0
    except Exception as exc:
        print(f"capture failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
