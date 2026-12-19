from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from support import READ_PDF, REPO_ROOT, run_cli

LEGACY_ADAPTER = REPO_ROOT / "adapters" / "vllm_legacy.py"
CURRENT_ADAPTER = REPO_ROOT / "adapters" / "vllm_current.py"


def legacy_python() -> Path:
    override = os.environ.get("TOOLCALL_REPLAY_LEGACY_PYTHON")
    path = (
        Path(override).expanduser()
        if override
        else REPO_ROOT / ".venv-legacy" / "bin" / "python"
    )
    if not path.exists():
        pytest.skip(
            f"legacy vLLM environment not found at {path}; install it from "
            "runs/vllm-0.22.1/requirements.lock with VLLM_TARGET_DEVICE=empty"
        )
    return path


def current_python() -> Path:
    override = os.environ.get("TOOLCALL_REPLAY_CURRENT_PYTHON")
    path = (
        Path(override).expanduser()
        if override
        else REPO_ROOT / ".venv-current" / "bin" / "python"
    )
    if not path.exists():
        pytest.skip(
            f"current vLLM environment not found at {path}; install the current "
            "checkout with VLLM_TARGET_DEVICE=empty"
        )
    return path


def test_live_isolate_legacy_finds_stable_boundary_pair() -> None:
    proc = run_cli(
        "isolate",
        READ_PDF,
        "--python",
        legacy_python(),
        "--adapter",
        LEGACY_ADAPTER,
        "--budget",
        "16",
        "--stability-runs",
        "3",
        "--json",
    )

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    result = json.loads(proc.stdout)
    assert result["command"] == "isolate"
    assert result["status"] == "found"
    assert result["exit_code"] == 0
    assert result["error"] is None
    assert result["trial_budget"] == 16
    assert result["trials_run"] == 16
    assert result["seed"] == 0
    assert result["alignment"]["verified"] is True
    assert result["fingerprint"]["vllm_commit"] == (
        "0decac0d96c42b49572498019f0a0e3600f50398"
    )

    pair = result["pair"]
    assert pair["failing"]["schedule_id"] == "recorded"
    assert pair["failing"]["boundaries"] == [2, 10, 18, 26]
    assert pair["failing"]["outcome"] == "fail"
    assert pair["failing"]["findings"] == ["INVALID_ARGUMENT_JSON"]
    assert pair["failing_arguments"] == '{"page": 1'

    assert pair["passing"]["schedule_id"] == "tag-20"
    assert pair["passing"]["kind"] == "tag_boundary"
    assert pair["passing"]["boundaries"] == [2, 10, 18, 20, 26]
    assert pair["passing"]["steps"] == 6
    assert pair["passing"]["outcome"] == "pass"
    assert pair["passing"]["findings"] == []
    assert pair["passing_arguments"] == '{"page": 1}'
    assert pair["passing"]["calls"][0]["value"] == {"page": 1}
    assert type(pair["passing"]["calls"][0]["value"]["page"]) is int

    assert pair["distance"] == 1
    assert pair["changed_offsets"] == [20]
    assert pair["added_offsets"] == [20]
    assert pair["removed_offsets"] == []
    assert pair["identical_inputs"] is True
    assert pair["identical_token_ids"] is True
    assert pair["identical_text"] is True
    assert pair["identical_request"] is True
    assert pair["stable"] is True
    observations = pair["stability"]["observations"]
    assert len(observations) == 3
    assert all(obs["failing_matches"] and obs["passing_matches"] for obs in observations)
    assert all(obs["failing_arguments"] == '{"page": 1' for obs in observations)
    assert all(obs["passing_arguments"] == '{"page": 1}' for obs in observations)

    passing_event_steps = [event["step"] for event in pair["passing"]["events"]]
    assert passing_event_steps == [2, 3, 4, 5]
    assert pair["passing"]["events"][-1]["arguments"] == "}"
    assert [event["step"] for event in pair["failing"]["events"]] == [2, 3, 4]


def test_live_isolate_current_parser_is_inconclusive_because_original_passes() -> None:
    proc = run_cli(
        "isolate",
        READ_PDF,
        "--python",
        current_python(),
        "--adapter",
        CURRENT_ADAPTER,
        "--json",
    )

    assert proc.returncode == 2, proc.stderr
    result = json.loads(proc.stdout)
    assert result["command"] == "isolate"
    assert result["status"] == "inconclusive"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "ORIGINAL_NOT_REPRODUCED"
    assert result["pair"] is None
    assert result["trials_run"] == 1
    assert len(result["trials"]) == 1
    baseline = result["baseline"]
    assert baseline["outcome"] == "pass"
    assert baseline["findings"] == []
    assert baseline["calls"][0]["arguments"] == '{"page": 1}'
    assert baseline["calls"][0]["value"] == {"page": 1}
