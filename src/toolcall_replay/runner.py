"""Parent-side worker launcher for replaying traces in isolated parser envs.

The parent owns trace validation, comparison and results. A worker receives
only input fields (request, tokenizer, chunks) and returns emitted events plus
an environment fingerprint. Nothing from ``observed``/``expected`` is sent to
the worker.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .trace import Trace


class WorkerError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        returncode: int | None = None,
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.returncode = returncode
        self.stderr = stderr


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
        "request": trace.request.model_dump(
            mode="json", exclude_none=True, exclude_unset=True
        ),
        "chunks": [chunk.model_dump(mode="json") for chunk in trace.chunks],
    }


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
    stderr and are only surfaced when the worker fails.
    """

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
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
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

    if proc.returncode != 0:
        raise WorkerError(
            "ADAPTER_ERROR",
            f"worker exited with status {proc.returncode}",
            returncode=proc.returncode,
            stderr=_tail(proc.stderr),
        )
    try:
        result = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            f"worker did not emit valid JSON on stdout: {exc.msg}",
            returncode=proc.returncode,
            stderr=_tail(proc.stderr),
        ) from None
    if not isinstance(result, dict) or not isinstance(result.get("events"), list):
        raise WorkerError(
            "ADAPTER_PROTOCOL_ERROR",
            "worker result is missing an 'events' list",
            returncode=proc.returncode,
            stderr=_tail(proc.stderr),
        )
    return result
