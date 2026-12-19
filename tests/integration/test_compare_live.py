from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from support import READ_PDF, REPO_ROOT, run_cli

LEGACY_COMMIT = "0decac0d96c42b49572498019f0a0e3600f50398"
CURRENT_COMMIT = "a8f6a7ada58c7e1a999d4b01c9dfe496b40ae708"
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


def test_live_compare_legacy_and_current_on_read_pdf(tmp_path) -> None:
    save_dir = tmp_path / "compare"
    proc = run_cli(
        "compare",
        READ_PDF,
        "--left-name",
        "vllm-0.22.1",
        "--left-python",
        legacy_python(),
        "--left-adapter",
        LEGACY_ADAPTER,
        "--right-name",
        "vllm-current",
        "--right-python",
        current_python(),
        "--right-adapter",
        CURRENT_ADAPTER,
        "--save-dir",
        save_dir,
        "--json",
    )

    assert proc.returncode == 1, proc.stderr
    assert proc.stderr == ""
    result = json.loads(proc.stdout)
    assert result["command"] == "compare"
    assert result["status"] == "fail"
    assert result["exit_code"] == 1

    assert result["inputs"]["identical"] is True
    assert result["inputs"]["left"]["steps"] == 5
    assert result["inputs"]["left"]["tokens"] == 27

    env_diffs = {d["field"] for d in result["environments"]["differences"]}
    assert {"adapter", "interface", "fingerprint.vllm_commit"} <= env_diffs

    assert result["emissions"]["first_diff_step"] == 2
    assert result["emissions"]["left_events"] == [
        {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""}
    ]
    assert result["emissions"]["right_events"] == [
        {"step": 2, "index": 0, "name": "read_pdf"}
    ]

    left_call = result["left"]["result"]["calls"][0]
    right_call = result["right"]["result"]["calls"][0]
    assert left_call["name"] == right_call["name"] == "read_pdf"
    assert left_call["arguments"] == '{"page": 1'
    assert left_call["json"]["valid"] is False
    assert [f["code"] for f in result["left"]["result"]["findings"]] == [
        "INVALID_ARGUMENT_JSON"
    ]
    assert result["left"]["result"]["status"] == "fail"

    assert right_call["arguments"] == '{"page": 1}'
    assert right_call["json"]["valid"] is True
    assert right_call["json"]["value"] == {"page": 1}
    assert type(right_call["json"]["value"]["page"]) is int
    assert right_call["schema"]["status"] == "pass"
    assert right_call["expected_values"]["status"] == "pass"
    assert result["right"]["result"]["status"] == "pass"
    assert result["right"]["result"]["findings"] == []

    assert result["calls"]["equal_raw"] is False
    assert result["calls"]["equal_semantic"] is False
    assert result["calls"]["differences"][0]["kind"] == "validity"
    assert result["verdict"]["equivalent"] is False

    left_fp = result["left"]["replay"]["fingerprint"]
    right_fp = result["right"]["replay"]["fingerprint"]
    assert left_fp["vllm_commit"] == LEGACY_COMMIT
    assert left_fp["vllm_version"] == "0.22.1"
    assert left_fp["adapter"] == "vllm_legacy"
    assert left_fp["adapter_interface"] == (
        "ToolParser.extract_tool_calls_streaming"
    )
    assert left_fp["parser_class"] == (
        "vllm.tool_parsers.qwen3coder_tool_parser.Qwen3CoderToolParser"
    )
    assert right_fp["vllm_commit"] == CURRENT_COMMIT
    assert "a8f6a7ada" in right_fp["vllm_version"]
    assert right_fp["adapter"] == "vllm_current"
    assert right_fp["adapter_interface"] == "Parser.parse_delta"
    assert right_fp["parser_class"].endswith("._Parser")
    assert result["left"]["replay"]["finish_status"] == "completed"
    assert result["right"]["replay"]["finish_status"] == "completed"

    raw_left = json.loads((save_dir / "left.json").read_text(encoding="utf-8"))
    raw_right = json.loads((save_dir / "right.json").read_text(encoding="utf-8"))
    saved = json.loads((save_dir / "comparison.json").read_text(encoding="utf-8"))
    assert raw_left["events"] == result["left"]["replay"]["events"]
    assert raw_right["events"] == result["right"]["replay"]["events"]
    assert raw_left["fingerprint"]["vllm_commit"] == LEGACY_COMMIT
    assert raw_right["fingerprint"]["vllm_commit"] == CURRENT_COMMIT
    assert saved == result


def test_live_compare_human_output(tmp_path) -> None:
    proc = run_cli(
        "compare",
        READ_PDF,
        "--left-name",
        "vllm-0.22.1",
        "--left-python",
        legacy_python(),
        "--left-adapter",
        LEGACY_ADAPTER,
        "--right-name",
        "vllm-current",
        "--right-python",
        current_python(),
        "--right-adapter",
        CURRENT_ADAPTER,
    )

    assert proc.returncode == 1
    assert proc.stderr == ""
    out = proc.stdout
    assert "Compare: vllm-0.22.1 vs vllm-current" in out
    assert "First emission difference: step 2" in out
    assert 'arguments=\'"page": 1\'' in out or '"page": 1' in out
    assert '{"page": 1}' in out
    assert "semantic_equal=false" in out
    assert "Result: DIFFERENT" in out


def test_replay_cli_with_current_parser_passes(tmp_path) -> None:
    proc = run_cli(
        "replay",
        READ_PDF,
        "--python",
        current_python(),
        "--adapter",
        CURRENT_ADAPTER,
        "--json",
    )

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    result = json.loads(proc.stdout)
    assert result["command"] == "replay"
    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["evidence"] == "replayed"
    assert result["findings"] == []
    call = result["calls"][0]
    assert call["name"] == "read_pdf"
    assert call["arguments"] == '{"page": 1}'
    assert call["json"]["value"] == {"page": 1}
    assert type(call["json"]["value"]["page"]) is int
    assert call["schema"]["status"] == "pass"
    assert result["replay"]["finish_status"] == "completed"
    assert result["replay"]["fingerprint"]["vllm_commit"] == CURRENT_COMMIT
    assert result["replay"]["recorded_observation_match"] is False
