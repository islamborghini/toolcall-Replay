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
LEGACY_PYTHON = ROOT / ".venv-legacy" / "bin" / "python"
ADAPTER = ROOT / "adapters" / "vllm_legacy.py"
SETUP_COMMANDS = [
    "git clone --depth 1 --branch v0.22.1 https://github.com/vllm-project/vllm.git ../toolcall-vllm-0221",
    "uv venv --python 3.12 .venv-legacy",
    "VLLM_TARGET_DEVICE=empty uv pip install --python .venv-legacy/bin/python -e ../toolcall-vllm-0221",
    "uv sync --python 3.12",
    ".venv/bin/python scripts/record_legacy_run.py",
]


def write_lock(fingerprint: dict[str, Any]) -> None:
    proc = subprocess.run(
        ["uv", "pip", "freeze", "--python", str(LEGACY_PYTHON)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    lines = [
        line
        for line in proc.stdout.splitlines()
        if not line.startswith("-e file://")
    ]
    header = [
        "# Dependency lock for the legacy probe environment (uv pip freeze output below).",
        f"# Python {fingerprint['python']} on {fingerprint['platform']}.",
        "# The editable vLLM checkout path is redacted; it was:",
        f"#   repo: {fingerprint['vllm_repo_remote']}",
        f"#   tag v0.22.1 @ {fingerprint['vllm_commit']}",
        f"#   distribution: {fingerprint.get('vllm_distribution_version')} "
        f"(module __version__: {fingerprint['vllm_version']}), editable, "
        "built with VLLM_TARGET_DEVICE=empty",
        f"#   setup: {SETUP_COMMANDS[0]}",
        f"#   setup: {SETUP_COMMANDS[1]}",
        f"#   setup: {SETUP_COMMANDS[2]}",
        "-e file://$VLLM_CHECKOUT",
    ]
    lock = "\n".join(header + lines) + "\n"
    if str(ROOT) in lock or "/Users/" in lock:
        raise SystemExit("refusing to write lock containing an absolute local path")
    (OUT_DIR / "requirements.lock").write_text(lock, encoding="utf-8")


def main() -> int:
    trace_path = ROOT / TRACE_REL
    trace = load_trace(trace_path)
    payload = build_probe_payload(trace)

    runs = [
        run_worker(payload, python=LEGACY_PYTHON, adapter=ADAPTER, timeout=300)
        for _ in range(2)
    ]
    if not all(run.get("ok") for run in runs):
        raise SystemExit("probe run failed: " + json.dumps(runs, indent=2))

    recorded = normalize_events(
        [event.model_dump(exclude_none=True) for event in (trace.observed or [])]
    )
    normalized = [normalize_events(run["events"]) for run in runs]
    fresh_match = normalized[0] == normalized[1]
    recorded_match = all(events == recorded for events in normalized)

    result = inspect_trace(trace, events=runs[0]["events"], evidence="replayed")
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

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(artifact, indent=2, ensure_ascii=False) + "\n"
    if str(ROOT) in raw or "/Users/" in raw:
        raise SystemExit("refusing to write run containing an absolute local path")
    (OUT_DIR / "read_pdf.json").write_text(raw, encoding="utf-8")
    write_lock(runs[0]["fingerprint"])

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
