from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from support import (
    READ_PDF,
    load_fixture,
    make_trace_dict,
    run_cli,
    write_json,
)
from toolcall_replay.compare import (
    compare_emissions,
    compare_inputs,
    flatten_token_stream,
)
from toolcall_replay.trace import trace_from_dict

LEGACY_EVENTS = [
    {"step": 2, "index": 0, "id": "call_left", "name": "read_pdf", "arguments": ""},
    {"step": 3, "index": 0, "arguments": "{"},
    {"step": 4, "index": 0, "arguments": '"page": 1'},
]
FIXED_EVENTS = [
    {"step": 2, "index": 0, "id": "call_right", "name": "read_pdf", "arguments": ""},
    {"step": 3, "index": 0, "arguments": "{"},
    {"step": 4, "index": 0, "arguments": '"page": 1}'},
]


def write_worker(tmp_path: Path, name: str, events: list[dict], **overrides) -> Path:
    result = {
        "ok": True,
        "adapter": "fake",
        "interface": "parse_delta",
        "parser": "qwen3_coder",
        "finish_status": "completed",
        "fingerprint": {
            "vllm_version": "0.22.1",
            "vllm_commit": "a" * 40,
            "python": "3.12.12",
        },
        "events": events,
        "content_events": [],
        "error": None,
    }
    result.update(overrides)
    path = tmp_path / f"{name}.py"
    path.write_text(f"import json\nprint(json.dumps({result!r}))\n", encoding="utf-8")
    return path


def compare_args(left: Path, right: Path, *extra: object) -> list[object]:
    return [
        "compare",
        READ_PDF,
        "--left-python",
        sys.executable,
        "--left-adapter",
        left,
        "--right-python",
        sys.executable,
        "--right-adapter",
        right,
        *extra,
    ]


def test_compare_reports_first_emission_difference_and_final_calls(tmp_path) -> None:
    left = write_worker(tmp_path, "left", LEGACY_EVENTS)
    right = write_worker(
        tmp_path,
        "right",
        FIXED_EVENTS,
        adapter="vllm_current",
        fingerprint={
            "vllm_version": "0.23.0",
            "vllm_commit": "b" * 40,
            "python": "3.12.12",
        },
    )

    proc = run_cli(*compare_args(left, right, "--json"))

    assert proc.returncode == 1, proc.stderr
    assert proc.stderr == ""
    result = json.loads(proc.stdout)
    assert result["command"] == "compare"
    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert result["error"] is None

    assert result["inputs"]["identical"] is True
    assert result["inputs"]["changed_boundaries"] == []
    assert result["inputs"]["flattened_text"].endswith("</tool_call>")
    assert len(result["inputs"]["token_ids"]) == 27

    assert result["environments"]["identical"] is False
    env_fields = {d["field"] for d in result["environments"]["differences"]}
    assert {"adapter", "fingerprint.vllm_commit", "fingerprint.vllm_version"} <= env_fields

    emissions = result["emissions"]
    assert emissions["differ"] is True
    assert emissions["first_diff_step"] == 4
    assert emissions["left_events"] == [
        {"step": 4, "index": 0, "arguments": '"page": 1'}
    ]
    assert emissions["right_events"] == [
        {"step": 4, "index": 0, "arguments": '"page": 1}'}
    ]

    calls = result["calls"]
    assert calls["equal_raw"] is False
    assert calls["equal_semantic"] is False
    assert calls["differences"][0]["index"] == 0
    assert calls["differences"][0]["kind"] == "validity"
    assert calls["calls"][0]["left"]["arguments"] == '{"page": 1'
    assert calls["calls"][0]["right"]["arguments"] == '{"page": 1}'
    assert calls["calls"][0]["left"]["json_valid"] is False
    assert calls["calls"][0]["right"]["json_valid"] is True
    assert calls["calls"][0]["right"]["value"] == {"page": 1}

    assert result["left"]["result"]["status"] == "fail"
    assert [f["code"] for f in result["left"]["result"]["findings"]] == [
        "INVALID_ARGUMENT_JSON"
    ]
    assert result["right"]["result"]["status"] == "pass"
    assert result["right"]["result"]["findings"] == []
    assert result["left"]["replay"]["events"][0]["id"] == "call_left"
    assert result["right"]["replay"]["events"][0]["id"] == "call_right"
    assert result["left"]["replay"]["recorded_observation_match"] is True
    assert result["right"]["replay"]["recorded_observation_match"] is False

    verdict = result["verdict"]
    assert verdict["equivalent"] is False
    assert verdict["timing_only_difference"] is False
    assert verdict["findings_left"] == ["INVALID_ARGUMENT_JSON"]
    assert verdict["findings_right"] == []


def test_compare_timing_only_difference_is_equivalent(tmp_path) -> None:
    left = write_worker(tmp_path, "left", FIXED_EVENTS)
    delayed = [
        {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""},
        {"step": 3, "index": 0, "arguments": "{"},
        {"step": 4, "index": 0, "arguments": '"page": 1'},
        {"step": 5, "index": 0, "arguments": "}"},
    ]
    right = write_worker(tmp_path, "right", delayed)

    proc = run_cli(*compare_args(left, right, "--json"))

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["emissions"]["first_diff_step"] == 4
    assert result["calls"]["equal_raw"] is True
    assert result["calls"]["equal_semantic"] is True
    assert result["verdict"]["equivalent"] is True
    assert result["verdict"]["timing_only_difference"] is True
    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["calls"]["differences"] == []


def test_compare_identical_runs_have_no_emission_difference(tmp_path) -> None:
    left = write_worker(tmp_path, "left", FIXED_EVENTS)
    right = write_worker(tmp_path, "right", FIXED_EVENTS)

    proc = run_cli(*compare_args(left, right, "--json"))

    assert proc.returncode == 0
    result = json.loads(proc.stdout)
    assert result["emissions"]["differ"] is False
    assert result["emissions"]["first_diff_step"] is None
    assert result["verdict"]["equivalent"] is True
    assert result["verdict"]["timing_only_difference"] is False
    assert result["inputs"]["identical"] is True
    assert result["environments"]["identical"] is True


def test_compare_human_output_reports_difference(tmp_path) -> None:
    left = write_worker(tmp_path, "left", LEGACY_EVENTS)
    right = write_worker(tmp_path, "right", FIXED_EVENTS)

    proc = run_cli(*compare_args(left, right))

    assert proc.returncode == 1
    assert proc.stderr == ""
    out = proc.stdout
    assert "Compare: left vs right" in out
    assert "First emission difference: step 4" in out
    assert "Final calls: raw_equal=false semantic_equal=false" in out
    assert "Result: DIFFERENT" in out
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)


def test_compare_human_output_reports_timing_only_equivalent(tmp_path) -> None:
    left = write_worker(tmp_path, "left", FIXED_EVENTS)
    delayed = [
        {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""},
        {"step": 3, "index": 0, "arguments": "{"},
        {"step": 4, "index": 0, "arguments": '"page": 1'},
        {"step": 5, "index": 0, "arguments": "}"},
    ]
    right = write_worker(tmp_path, "right", delayed)

    proc = run_cli(*compare_args(left, right))

    assert proc.returncode == 0
    assert "Result: EQUIVALENT" in proc.stdout
    assert "emission timing differs only" in proc.stdout


def test_compare_saves_raw_results_and_comparison(tmp_path) -> None:
    left = write_worker(tmp_path, "left", LEGACY_EVENTS)
    right = write_worker(tmp_path, "right", FIXED_EVENTS)
    save_dir = tmp_path / "saved"

    proc = run_cli(*compare_args(left, right, "--json", "--save-dir", save_dir))

    assert proc.returncode == 1
    result = json.loads(proc.stdout)
    assert result["saved"] == {
        "dir": str(save_dir),
        "left": "left.json",
        "right": "right.json",
        "comparison": "comparison.json",
    }
    raw_left = json.loads((save_dir / "left.json").read_text())
    raw_right = json.loads((save_dir / "right.json").read_text())
    saved_comparison = json.loads((save_dir / "comparison.json").read_text())
    assert raw_left["events"] == LEGACY_EVENTS
    assert raw_right["events"] == FIXED_EVENTS
    assert saved_comparison == result


def test_compare_schedule_overrides_report_changed_boundaries(tmp_path) -> None:
    data = load_fixture()
    base = trace_from_dict(data)
    split = json.loads(json.dumps(data))
    chunk = split["chunks"][3]
    # Split "parameter>\n</function>\n</tool_call>" after the two tokens
    # "parameter" and ">": same flattened ids and text, one added boundary.
    split["chunks"][3:4] = [
        {"text": "parameter>", "ids": [15704, 29]},
        {"text": "\n</function>\n</tool_call>", "ids": [198, 510, 1628, 29, 198, 248059]},
    ]
    split_path = write_json(tmp_path / "split.json", split)
    split_trace = trace_from_dict(split)

    inputs = compare_inputs(base, split_trace)
    assert inputs["identical"] is True
    assert inputs["changed_boundaries"] == [20]
    assert flatten_token_stream(base)["ids"] == flatten_token_stream(split_trace)["ids"]

    worker = write_worker(tmp_path, "worker", FIXED_EVENTS)
    proc = run_cli(
        "compare",
        READ_PDF,
        "--left-trace",
        split_path,
        "--left-python",
        sys.executable,
        "--left-adapter",
        worker,
        "--right-python",
        sys.executable,
        "--right-adapter",
        worker,
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["inputs"]["identical"] is True
    assert result["inputs"]["left"]["steps"] == 6
    assert result["inputs"]["right"]["steps"] == 5
    assert result["inputs"]["changed_boundaries"] == [20]


def test_compare_reports_input_differences(tmp_path) -> None:
    data = load_fixture()
    changed = json.loads(json.dumps(data))
    changed["chunks"][0]["text"] = "different"
    changed_path = write_json(tmp_path / "changed.json", changed)
    worker = write_worker(tmp_path, "worker", FIXED_EVENTS)

    proc = run_cli(
        "compare",
        READ_PDF,
        "--right-trace",
        changed_path,
        "--left-python",
        sys.executable,
        "--left-adapter",
        worker,
        "--right-python",
        sys.executable,
        "--right-adapter",
        worker,
        "--json",
    )

    result = json.loads(proc.stdout)
    assert result["inputs"]["identical"] is False
    assert {d["field"] for d in result["inputs"]["differences"]} == {"text"}
    assert result["inputs"]["flattened_text"] is None


def test_compare_worker_failure_reports_side_and_exit_two(tmp_path) -> None:
    left = write_worker(tmp_path, "left", LEGACY_EVENTS)

    proc = run_cli(
        "compare",
        READ_PDF,
        "--left-python",
        sys.executable,
        "--left-adapter",
        left,
        "--right-python",
        "/nonexistent/python",
        "--right-adapter",
        "/nonexistent/adapter.py",
        "--json",
    )

    assert proc.returncode == 2
    assert proc.stderr != ""
    result = json.loads(proc.stdout)
    assert result["command"] == "compare"
    assert result["status"] == "error"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "ADAPTER_UNAVAILABLE"
    assert result["error"]["details"]["side"] == "right"
    assert result["left"]["events"] == LEGACY_EVENTS
    assert result["right"] is None

    human = run_cli(
        "compare",
        READ_PDF,
        "--left-python",
        sys.executable,
        "--left-adapter",
        left,
        "--right-python",
        "/nonexistent/python",
        "--right-adapter",
        "/nonexistent/adapter.py",
    )
    assert human.returncode == 2
    assert human.stdout == ""
    assert "ADAPTER_UNAVAILABLE" in human.stderr


def test_compare_invalid_trace_exits_two_before_workers(tmp_path) -> None:
    data = load_fixture()
    data["observed"][0]["index"] = -1
    bad = write_json(tmp_path / "bad.json", data)

    proc = run_cli(
        "compare",
        bad,
        "--left-python",
        "/nonexistent/python",
        "--left-adapter",
        "/nonexistent/a.py",
        "--right-python",
        "/nonexistent/python",
        "--right-adapter",
        "/nonexistent/b.py",
        "--json",
    )

    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["command"] == "compare"
    assert result["status"] == "invalid"
    assert result["error"]["code"] == "INVALID_TRACE"
    assert result["left"] is None
    assert result["right"] is None


def test_compare_incomplete_replay_exits_two(tmp_path) -> None:
    left = write_worker(tmp_path, "left", LEGACY_EVENTS)
    right = write_worker(
        tmp_path, "right", FIXED_EVENTS, finish_status="incomplete"
    )

    proc = run_cli(*compare_args(left, right, "--json"))

    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["command"] == "compare"
    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["verdict"]["equivalent"] is None
    assert result["left"]["result"]["status"] == "fail"
    assert result["right"]["result"]["status"] == "incomplete"

    human = run_cli(*compare_args(left, right))
    assert human.returncode == 2
    assert "Result: INCOMPLETE" in human.stdout
    assert "INCOMPLETE_TRACE" in human.stderr


def test_compare_rejects_invalid_timeout_and_missing_flags(tmp_path) -> None:
    worker = write_worker(tmp_path, "worker", FIXED_EVENTS)
    bad_timeout = run_cli(
        *compare_args(worker, worker, "--timeout", "0", "--json")
    )
    assert bad_timeout.returncode == 2
    assert bad_timeout.stdout == ""
    assert "timeout must be" in bad_timeout.stderr

    missing = run_cli("compare", READ_PDF, "--json")
    assert missing.returncode == 2
    assert missing.stdout == ""
    assert "required" in missing.stderr


def test_compare_emissions_ignores_transient_ids_and_type() -> None:
    left = [
        {"step": 2, "index": 0, "id": "call_a", "type": "function", "name": "x", "arguments": ""},
        {"step": 3, "index": 0, "arguments": "{}"},
    ]
    right = [
        {"step": 2, "index": 0, "id": "call_b", "name": "x", "arguments": ""},
        {"step": 3, "index": 0, "arguments": "{}"},
    ]

    result = compare_emissions(left, right)

    assert result["differ"] is False
    assert result["first_diff_step"] is None


def test_compare_environment_tolerates_missing_fingerprint(tmp_path) -> None:
    left = write_worker(tmp_path, "left", FIXED_EVENTS, fingerprint=None)
    right = write_worker(tmp_path, "right", FIXED_EVENTS, fingerprint=None)

    proc = run_cli(*compare_args(left, right, "--json"))

    assert proc.returncode == 0
    result = json.loads(proc.stdout)
    assert result["environments"]["identical"] is True
