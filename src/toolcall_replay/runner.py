"""Parent-side worker launcher for replaying traces in isolated parser envs.

The parent owns trace validation, comparison and results. A worker receives
only input fields (request, tokenizer, chunks) and returns emitted events plus
an environment fingerprint. Nothing from ``observed``/``expected`` is sent to
the worker.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .trace import DeltaEvent, Trace

PARSER_FAILURE_STAGE = "extract_tool_calls_streaming"
PARSER_FAILURE_STAGES = (PARSER_FAILURE_STAGE, "parse_delta")
TRANSIENT_EVENT_FIELDS = ("id", "type")
FINISH_STATUSES = ("completed", "incomplete")
MAX_TIMEOUT_SECONDS = 1_000_000.0


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _contains_non_finite(value: Any) -> bool:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, float):
            if not math.isfinite(item):
                return True
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return False


def normalize_events(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Strip transient delta metadata (server call id, type) for comparisons."""

    return [
        {
            key: value
            for key, value in event.items()
            if key not in TRANSIENT_EVENT_FIELDS
        }
        for event in events
    ]


class WorkerError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        returncode: int | None = None,
        stderr: str = "",
        result: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.returncode = returncode
        self.stderr = stderr
        self.result = result


def _tail(value: Any, limit: int = 4000) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return str(value)[-limit:]


def build_probe_payload(trace: Trace) -> dict[str, Any]:
    """Return only the parser input fields needed by a legacy worker."""

    return {
        "schema_version": trace.schema_version,
        "engine": {"parser": trace.engine.parser},
        "tokenizer": trace.tokenizer.model_dump(mode="json", exclude_none=True),
        "request": trace.request.model_dump(mode="json", exclude_none=True),
        "chunks": [chunk.model_dump(mode="json") for chunk in trace.chunks],
    }


def _worker_error_detail(parsed: Any) -> str:
    if not isinstance(parsed, dict):
        return ""
    error = parsed.get("error")
    if not isinstance(error, dict):
        return ""
    return f": {error.get('type', 'Error')}: {error.get('message', '')}"


def _validate_worker_result(
    parsed: dict[str, Any], proc_stderr: str, *, returncode: int | None = None
) -> dict[str, Any]:
    if not isinstance(parsed.get("events"), list):
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            "worker result is missing an 'events' list",
            returncode=returncode,
            stderr=proc_stderr,
            result=parsed,
        )
    if parsed.get("ok") is not True:
        error = parsed.get("error") if isinstance(parsed.get("error"), dict) else {}
        stage = str(error.get("stage", "unknown"))
        code = (
            "PARSER_EXCEPTION"
            if stage in PARSER_FAILURE_STAGES
            else "ADAPTER_ERROR"
        )
        detail = (
            f"{error.get('type', 'Error')}: {error.get('message', 'unknown error')}"
        )
        raise WorkerError(
            code,
            f"worker failed at {stage}: {detail}",
            returncode=returncode,
            stderr=proc_stderr,
            result=parsed,
        )

    validated_events: list[dict[str, Any]] = []
    for position, event in enumerate(parsed["events"]):
        try:
            validated = DeltaEvent.model_validate(event)
        except ValidationError as exc:
            first = exc.errors()[0]
            location = ".".join(str(part) for part in first.get("loc", ())) or "<event>"
            raise WorkerError(
                "ADAPTER_PROTOCOL_ERROR",
                f"worker event {position} is invalid: {location}: {first.get('msg')}",
                returncode=returncode,
                stderr=proc_stderr,
                result=parsed,
            ) from None
        validated_events.append(validated.model_dump(exclude_none=True))

    if "content_events" in parsed and not isinstance(parsed["content_events"], list):
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            "worker result 'content_events' must be a list",
            returncode=returncode,
            stderr=proc_stderr,
            result=parsed,
        )

    finish_status = parsed.get("finish_status")
    if not isinstance(finish_status, str) or finish_status not in FINISH_STATUSES:
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            "worker result is missing a valid finish_status "
            f"(expected one of {list(FINISH_STATUSES)}, got {finish_status!r})",
            returncode=returncode,
            stderr=proc_stderr,
            result=parsed,
        )

    result = dict(parsed)
    result["events"] = validated_events
    return result


def _validate_event_list(
    events: list[Any],
    *,
    context: str,
    proc_stderr: str,
    returncode: int | None,
    parsed: dict[str, Any],
) -> list[dict[str, Any]]:
    validated_events: list[dict[str, Any]] = []
    for position, event in enumerate(events):
        try:
            validated = DeltaEvent.model_validate(event)
        except ValidationError as exc:
            first = exc.errors()[0]
            location = ".".join(str(part) for part in first.get("loc", ())) or "<event>"
            raise WorkerError(
                "ADAPTER_PROTOCOL_ERROR",
                f"{context} event {position} is invalid: {location}: {first.get('msg')}",
                returncode=returncode,
                stderr=proc_stderr,
                result=parsed,
            ) from None
        validated_events.append(validated.model_dump(exclude_none=True))
    return validated_events


def _validate_worker_result(
    parsed: dict[str, Any], proc_stderr: str, *, returncode: int | None = None
) -> dict[str, Any]:
    if not isinstance(parsed.get("events"), list):
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            "worker result is missing an 'events' list",
            returncode=returncode,
            stderr=proc_stderr,
            result=parsed,
        )
    if parsed.get("ok") is not True:
        error = parsed.get("error") if isinstance(parsed.get("error"), dict) else {}
        stage = str(error.get("stage", "unknown"))
        code = (
            "PARSER_EXCEPTION"
            if stage in PARSER_FAILURE_STAGES
            else "ADAPTER_ERROR"
        )
        detail = (
            f"{error.get('type', 'Error')}: {error.get('message', 'unknown error')}"
        )
        raise WorkerError(
            code,
            f"worker failed at {stage}: {detail}",
            returncode=returncode,
            stderr=proc_stderr,
            result=parsed,
        )

    validated_events = _validate_event_list(
        parsed["events"],
        context="worker",
        proc_stderr=proc_stderr,
        returncode=returncode,
        parsed=parsed,
    )

    if "content_events" in parsed and not isinstance(parsed["content_events"], list):
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            "worker result 'content_events' must be a list",
            returncode=returncode,
            stderr=proc_stderr,
            result=parsed,
        )

    finish_status = parsed.get("finish_status")
    if not isinstance(finish_status, str) or finish_status not in FINISH_STATUSES:
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            "worker result is missing a valid finish_status "
            f"(expected one of {list(FINISH_STATUSES)}, got {finish_status!r})",
            returncode=returncode,
            stderr=proc_stderr,
            result=parsed,
        )

    result = dict(parsed)
    result["events"] = validated_events
    return result


def _execute_worker(
    payload: dict[str, Any],
    *,
    python: str | Path,
    adapter: str | Path,
    timeout: float,
) -> tuple[dict[str, Any], str, int]:
    """Run one worker process and return (parsed JSON object, stderr tail, rc)."""

    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
        or timeout > MAX_TIMEOUT_SECONDS
    ):
        raise WorkerError(
            "INVALID_ARGUMENT",
            "timeout must be a positive finite number of seconds up to "
            f"{MAX_TIMEOUT_SECONDS:g}, got {timeout!r}",
        )

    python_path = Path(python)
    adapter_path = Path(adapter)
    if not python_path.exists():
        raise WorkerError(
            "ADAPTER_UNAVAILABLE",
            f"worker python executable not found: {python_path}",
        )
    if not adapter_path.exists():
        raise WorkerError(
            "ADAPTER_UNAVAILABLE", f"adapter script not found: {adapter_path}"
        )

    try:
        proc = subprocess.run(
            [str(python_path), str(adapter_path)],
            input=json.dumps(payload, ensure_ascii=True),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise WorkerError(
            "ADAPTER_TIMEOUT",
            f"worker timed out after {timeout:g}s",
            stderr=_tail(exc.stderr),
        ) from None
    except OSError as exc:
        raise WorkerError(
            "ADAPTER_UNAVAILABLE",
            f"could not start worker {python_path}: {exc}",
        ) from None
    except (ValueError, OverflowError, UnicodeError) as exc:
        raise WorkerError(
            "ADAPTER_ERROR",
            f"could not run worker: {type(exc).__name__}: {exc}",
        ) from None

    parsed: Any = None
    if proc.stdout.strip():
        candidate: Any = None
        try:
            candidate = json.loads(proc.stdout, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            if proc.returncode == 0:
                raise WorkerError(
                    "ADAPTER_PROTOCOL_ERROR",
                    f"worker did not emit valid JSON on stdout: {exc.msg}",
                    returncode=proc.returncode,
                    stderr=_tail(proc.stderr),
                ) from None
        except (ValueError, RecursionError) as exc:
            if proc.returncode == 0:
                raise WorkerError(
                    "ADAPTER_PROTOCOL_ERROR",
                    f"worker did not emit valid JSON on stdout: {exc}",
                    returncode=proc.returncode,
                    stderr=_tail(proc.stderr),
                ) from None
        if candidate is not None:
            if _contains_non_finite(candidate):
                if proc.returncode == 0:
                    raise WorkerError(
                        "ADAPTER_PROTOCOL_ERROR",
                        "worker result contains non-finite numbers",
                        returncode=proc.returncode,
                        stderr=_tail(proc.stderr),
                    )
            else:
                parsed = candidate

    if proc.returncode != 0:
        raise WorkerError(
            "ADAPTER_ERROR",
            f"worker exited with status {proc.returncode}{_worker_error_detail(parsed)}",
            returncode=proc.returncode,
            stderr=_tail(proc.stderr),
            result=parsed if isinstance(parsed, dict) else None,
        )
    if not isinstance(parsed, dict):
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            "worker did not emit a JSON object on stdout",
            returncode=proc.returncode,
            stderr=_tail(proc.stderr),
        )
    return parsed, _tail(proc.stderr), proc.returncode


def run_worker(
    payload: dict[str, Any],
    *,
    python: str | Path,
    adapter: str | Path,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Run one worker process against an input-only payload.

    The worker is a Python executable plus an adapter script; it reads JSON on
    stdin and writes one JSON result on stdout. Library diagnostics go to
    stderr and are only surfaced when the worker fails. A worker that reports
    ``ok: false`` raises ``PARSER_EXCEPTION`` (parser boundary failure) or
    ``ADAPTER_ERROR`` (setup/adapter failure).
    """

    parsed, stderr, returncode = _execute_worker(
        payload, python=python, adapter=adapter, timeout=timeout
    )
    return _validate_worker_result(parsed, stderr, returncode=returncode)


def run_trials(
    base_payload: dict[str, Any],
    trials: list[dict[str, Any]],
    *,
    python: str | Path,
    adapter: str | Path,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Run several schedules in one worker process.

    Each trial is ``{"trial_id": str, "chunks": [...]}``. The adapter must
    create fresh parser and request state per trial. Adapter-level failures
    raise ``WorkerError``; per-trial parser exceptions are returned as trial
    results with ``ok: false`` so a sweep can continue.
    """

    if not isinstance(trials, list) or not trials:
        raise WorkerError("INVALID_ARGUMENT", "run_trials requires a non-empty trials list")
    batch_payload = {
        key: value for key, value in base_payload.items() if key != "chunks"
    }
    batch_payload["trials"] = trials
    parsed, stderr, returncode = _execute_worker(
        batch_payload, python=python, adapter=adapter, timeout=timeout
    )
    if parsed.get("ok") is not True:
        error = parsed.get("error") if isinstance(parsed.get("error"), dict) else {}
        stage = str(error.get("stage", "unknown"))
        code = (
            "PARSER_EXCEPTION"
            if stage in PARSER_FAILURE_STAGES
            else "ADAPTER_ERROR"
        )
        detail = f"{error.get('type', 'Error')}: {error.get('message', 'unknown error')}"
        raise WorkerError(
            code,
            f"worker failed at {stage}: {detail}",
            returncode=returncode,
            stderr=stderr,
            result=parsed,
        )
    raw_trials = parsed.get("trials")
    if not isinstance(raw_trials, list):
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            "worker result is missing a 'trials' list",
            returncode=returncode,
            stderr=stderr,
            result=parsed,
        )
    if len(raw_trials) != len(trials):
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            f"worker returned {len(raw_trials)} trial result(s) for "
            f"{len(trials)} requested trial(s)",
            returncode=returncode,
            stderr=stderr,
            result=parsed,
        )

    validated_trials: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for position, (requested, raw) in enumerate(zip(trials, raw_trials)):
        if not isinstance(raw, dict):
            raise WorkerError(
                "ADAPTER_PROTOCOL_ERROR",
                f"worker trial {position} result is not an object",
                returncode=returncode,
                stderr=stderr,
                result=parsed,
            )
        trial_id = raw.get("trial_id")
        if not isinstance(trial_id, str) or trial_id != requested.get("trial_id"):
            raise WorkerError(
                "ADAPTER_PROTOCOL_ERROR",
                f"worker trial {position} has unexpected trial_id {trial_id!r}",
                returncode=returncode,
                stderr=stderr,
                result=parsed,
            )
        if trial_id in seen_ids:
            raise WorkerError(
                "ADAPTER_PROTOCOL_ERROR",
                f"worker returned duplicate trial_id {trial_id!r}",
                returncode=returncode,
                stderr=stderr,
                result=parsed,
            )
        seen_ids.add(trial_id)
        events = raw.get("events")
        if not isinstance(events, list):
            raise WorkerError(
                "ADAPTER_PROTOCOL_ERROR",
                f"worker trial {position} is missing an 'events' list",
                returncode=returncode,
                stderr=stderr,
                result=parsed,
            )
        content_events = raw.get("content_events", [])
        if not isinstance(content_events, list):
            raise WorkerError(
                "ADAPTER_PROTOCOL_ERROR",
                f"worker trial {position} 'content_events' must be a list",
                returncode=returncode,
                stderr=stderr,
                result=parsed,
            )
        reasoning_events = raw.get("reasoning_events", [])
        if not isinstance(reasoning_events, list):
            raise WorkerError(
                "ADAPTER_PROTOCOL_ERROR",
                f"worker trial {position} 'reasoning_events' must be a list",
                returncode=returncode,
                stderr=stderr,
                result=parsed,
            )
        if raw.get("ok") is True:
            validated_events = _validate_event_list(
                events,
                context=f"worker trial {position}",
                proc_stderr=stderr,
                returncode=returncode,
                parsed=parsed,
            )
            finish_status = raw.get("finish_status")
            if not isinstance(finish_status, str) or finish_status not in FINISH_STATUSES:
                raise WorkerError(
                    "ADAPTER_PROTOCOL_ERROR",
                    f"worker trial {position} is missing a valid finish_status "
                    f"(got {finish_status!r})",
                    returncode=returncode,
                    stderr=stderr,
                    result=parsed,
                )
            validated_trials.append(
                {
                    "trial_id": trial_id,
                    "ok": True,
                    "events": validated_events,
                    "content_events": content_events,
                    "reasoning_events": reasoning_events,
                    "finish_status": finish_status,
                    "error": None,
                }
            )
        else:
            error = raw.get("error")
            if not isinstance(error, dict):
                error = {
                    "type": "UnknownError",
                    "message": "worker trial failed without error details",
                }
            safe_events = (
                list(events)
                if all(isinstance(event, Mapping) for event in events)
                else []
            )
            validated_trials.append(
                {
                    "trial_id": trial_id,
                    "ok": False,
                    "events": safe_events,
                    "content_events": content_events,
                    "reasoning_events": reasoning_events,
                    "finish_status": (
                        raw.get("finish_status")
                        if isinstance(raw.get("finish_status"), str)
                        else "error"
                    ),
                    "error": error,
                }
            )

    return {
        "ok": True,
        "adapter": parsed.get("adapter"),
        "interface": parsed.get("interface"),
        "parser": parsed.get("parser"),
        "fingerprint": parsed.get("fingerprint"),
        "trials": validated_trials,
        "error": None,
    }
