#!/usr/bin/env python3
"""Record two fresh legacy-parser runs into runs/vllm-0.22.1/.

Usage (from the repository root):

    uv sync --python 3.12
    .venv/bin/python scripts/record_legacy_run.py

The worker runs in .venv-legacy, which must contain vLLM tag v0.22.1 built
with VLLM_TARGET_DEVICE=empty. Only input fields are sent to the worker; the
recorded observation and expected calls stay in this parent process.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from toolcall_replay.compare import inspect_trace
from toolcall_replay.runner import (
    WorkerError,
    build_probe_payload,
    normalize_events,
    run_worker,
)
from toolcall_replay.trace import load_trace

TRACE_REL = "fixtures/qwen3/read_pdf.json"
OUT_DIR = ROOT / "runs" / "vllm-0.22.1"
LOCK_REL = "runs/vllm-0.22.1/requirements.lock"
LEGACY_PYTHON = ROOT / ".venv-legacy" / "bin" / "python"
ADAPTER = ROOT / "adapters" / "vllm_legacy.py"
VLLM_REPO = "https://github.com/vllm-project/vllm.git"
VLLM_TAG = "v0.22.1"
VLLM_COMMIT = "0decac0d96c42b49572498019f0a0e3600f50398"
VLLM_REQUIREMENT = f"vllm @ git+{VLLM_REPO}@{VLLM_COMMIT}"
SETUP_COMMANDS = [
    "uv venv --python 3.12 .venv-legacy",
    f"VLLM_TARGET_DEVICE=empty uv pip install --python .venv-legacy/bin/python -r {LOCK_REL}",
    "uv sync --python 3.12",
    ".venv/bin/python scripts/record_legacy_run.py",
]
PINNED_REQUIREMENT = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[^\]]+\])?==[^\s;]+(\s*;.*)?$"
)
FORBIDDEN_MARKERS = (
    str(ROOT),
    "/Users/",
    "/private/",
    "/tmp/",
    "file://",
    "$VLLM_CHECKOUT",
)
WINDOWS_ABS = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]")


def _is_vllm_requirement(line: str) -> bool:
    return (
        re.match(
            r"^vllm(?:\[[^\]]+\])?(?:\s*(?:===?|@|;|$))",
            line.strip(),
            re.IGNORECASE,
        )
        is not None
    )


def _check_forbidden(text: str, what: str) -> None:
    for marker in FORBIDDEN_MARKERS:
        if marker in text:
            raise SystemExit(
                f"refusing to write {what} containing forbidden text {marker!r}"
            )
    if WINDOWS_ABS.search(text):
        raise SystemExit(
            f"refusing to write {what} containing an absolute Windows path"
        )


def freeze_output() -> str:
    proc = subprocess.run(
        ["uv", "pip", "freeze", "--python", str(LEGACY_PYTHON)],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    return proc.stdout


def build_lock_text(
    fingerprint: dict[str, Any], freeze_output: str, *, platform_name: str | None = None
) -> str:
    commit = fingerprint.get("vllm_commit")
    if commit != VLLM_COMMIT:
        raise SystemExit(
            f"refusing to record unexpected vLLM commit {commit!r}; "
            f"expected {VLLM_COMMIT}"
        )
    pins: list[str] = []
    for raw_line in freeze_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(("-e ", "--editable")) or "file://" in line:
            continue
        if _is_vllm_requirement(line):
            continue
        if not PINNED_REQUIREMENT.match(line):
            raise SystemExit(
                f"refusing to write non-pinned requirement from freeze: {line}"
            )
        pins.append(line)
    if not pins:
        raise SystemExit("uv pip freeze returned no pinned requirements")

    header = [
        "# Dependency lock for the legacy probe environment (uv pip freeze output).",
        f"# Python {fingerprint['python']} on {platform_name or fingerprint['platform']}.",
        f"# Measured vLLM source: {VLLM_REPO}",
        f"#   tag {VLLM_TAG} @ {commit}",
        f"#   distribution {fingerprint.get('vllm_distribution_version')} "
        f"(module __version__: {fingerprint['vllm_version']}), "
        "built with VLLM_TARGET_DEVICE=empty",
        "# The editable local checkout path is not stored; vLLM is pinned by commit below.",
        "# Drop-in install into a fresh Python 3.12 virtual environment:",
        "#   uv venv --python 3.12 .venv-legacy",
        f"#   VLLM_TARGET_DEVICE=empty uv pip install --python .venv-legacy/bin/python -r {LOCK_REL}",
    ]
    lock = "\n".join(header + [VLLM_REQUIREMENT] + pins) + "\n"
    _check_forbidden(lock, "lock")
    return lock


def main() -> int:
    trace_path = ROOT / TRACE_REL
    trace = load_trace(trace_path)
    payload = build_probe_payload(trace)

    runs = [
        run_worker(payload, python=LEGACY_PYTHON, adapter=ADAPTER, timeout=300)
        for _ in range(2)
    ]
    if not all(
        run.get("ok") is True and run.get("finish_status") == "completed"
        for run in runs
    ):
        raise SystemExit("probe run did not complete: " + json.dumps(runs, indent=2))

    recorded = normalize_events(
        [event.model_dump(exclude_none=True) for event in (trace.observed or [])]
    )
    normalized = [normalize_events(run["events"]) for run in runs]
    fresh_match = normalized[0] == normalized[1]
    recorded_match = all(events == recorded for events in normalized)

    result = inspect_trace(
        trace,
        events=runs[0]["events"],
        evidence="replayed",
        finish_status=runs[0]["finish_status"],
    )
    calls = result.get("calls") or []
    call = calls[0] if calls else None
    artifact = {
        "schema_version": 1,
        "kind": "probe_run",
        "evidence": "replayed",
        "trace": {
            "path": TRACE_REL,
            "sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        },
        "command": SETUP_COMMANDS[-1],
        "setup_commands": SETUP_COMMANDS[:-1],
        "reproduce": "uv run --python 3.12 pytest tests/integration/test_legacy_probe.py -q",
        "normalization": (
            "transient event metadata (tool call id and type) is stripped when "
            "comparing fresh runs and the recorded observation; raw values stay "
            "in the runs below"
        ),
        "runs": runs,
        "comparison": {
            "fresh_runs_match": fresh_match,
            "recorded_observation_match": recorded_match,
            "name": call["name"] if call else None,
            "assembled_arguments": call["arguments"] if call else None,
            "json_valid": call["json"]["valid"] if call else None,
            "findings": [finding["code"] for finding in result["findings"]],
            "status": result["status"],
        },
    }

    raw = json.dumps(artifact, indent=2, ensure_ascii=False) + "\n"
    _check_forbidden(raw, "run artifact")
    lock_text = build_lock_text(runs[0]["fingerprint"], freeze_output())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "read_pdf.json").write_text(raw, encoding="utf-8")
    (OUT_DIR / "requirements.lock").write_text(lock_text, encoding="utf-8")

    print("Emitted tool fragments (run 1, whitespace escaped):")
    for event in runs[0]["events"]:
        parts = [f"step {event['step']}", f"index {event['index']}"]
        if "id" in event:
            parts.append(f"id={json.dumps(event['id'], ensure_ascii=False)}")
        if "name" in event:
            parts.append(f"name={json.dumps(event['name'], ensure_ascii=False)}")
        if "arguments" in event:
            parts.append(
                f"arguments={json.dumps(event['arguments'], ensure_ascii=False)}"
            )
        print("  " + " ".join(parts))
    print()
    print(json.dumps(artifact["comparison"], indent=2, ensure_ascii=False))
    return 0 if (fresh_match and recorded_match) else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except WorkerError as exc:
        print(f"probe failed [{exc.code}]: {exc.message}", file=sys.stderr)
        if exc.stderr:
            print(exc.stderr[-4000:], file=sys.stderr)
        raise SystemExit(2) from None
