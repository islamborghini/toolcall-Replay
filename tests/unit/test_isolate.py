from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from support import READ_PDF, load_fixture, make_trace_dict, run_cli, write_json
from toolcall_replay.schedules import (
    VERIFIED_TOKEN_PIECES,
    _tag_end_offsets,
    generate_schedules,
    recorded_schedule,
    verify_alignment,
)
from toolcall_replay.trace import load_trace, trace_from_dict
from toolcall_replay.compare import compare_inputs, flatten_token_stream

FAKE_TEMPLATE = r'''
import json
import sys
from pathlib import Path

MODE = __MODE__

LOG = Path(__file__).with_suffix(".log")
with LOG.open("a", encoding="utf-8") as fh:
    fh.write("run\n")

RECORDED = [
    {"text": "\n\n<tool_call>", "ids": [271, 248058]},
    {"text": "\n<function=read_pdf>\n<", "ids": [198, 27, 1628, 86779, 38623, 29, 198, 27]},
    {"text": "parameter=page>\n1\n</", "ids": [15704, 28, 2799, 29, 198, 16, 198, 510]},
    {"text": "parameter>\n</function>\n</tool_call>", "ids": [15704, 29, 198, 510, 1628, 29, 198, 248059]},
    {"text": "", "ids": [248046], "finished": True},
]


def strip(chunks):
    return [(c["text"], tuple(c["ids"]), bool(c.get("finished"))) for c in chunks]


def is_recorded(chunks):
    return strip(chunks) == strip(RECORDED)


def trial_result(chunks, trial_id=None):
    fail_events = [
        {"step": 2, "index": 0, "id": "call_fake", "name": "read_pdf", "arguments": ""},
        {"step": 3, "index": 0, "arguments": "{"},
        {"step": 4, "index": 0, "arguments": '"page": 1'},
    ]
    pass_events = [
        {"step": 1, "index": 0, "name": "read_pdf", "arguments": ""},
        {"step": 2, "index": 0, "arguments": "{"},
        {"step": 3, "index": 0, "arguments": '"page": 1}'},
    ]
    pass2_events = [
        {"step": 1, "index": 0, "name": "read_pdf", "arguments": ""},
        {"step": 2, "index": 0, "arguments": "{"},
        {"step": 3, "index": 0, "arguments": '"page": 2}'},
    ]
    if MODE == "always_pass":
        events = pass_events
    elif MODE == "never_pass":
        events = fail_events
    elif is_recorded(chunks):
        events = fail_events
    elif MODE == "unstable" and trial_id == "passing":
        events = pass2_events
    else:
        events = pass_events
    return {
        "ok": True,
        "events": events,
        "content_events": [],
        "finish_status": "completed",
        "error": None,
    }


payload = json.loads(sys.stdin.read())
fp = {"vllm_version": "fake", "vllm_commit": "f" * 40, "python": "3"}
if isinstance(payload.get("trials"), list):
    trials = []
    for trial in payload["trials"]:
        res = trial_result(trial["chunks"], trial.get("trial_id"))
        res["trial_id"] = trial["trial_id"]
        trials.append(res)
    print(json.dumps({
        "ok": True, "adapter": "fake", "interface": "parse_delta",
        "parser": "qwen3_coder", "fingerprint": fp, "trials": trials, "error": None,
    }))
else:
    res = trial_result(payload["chunks"])
    res.update({
        "adapter": "fake", "interface": "parse_delta", "parser": "qwen3_coder",
        "fingerprint": fp,
    })
    print(json.dumps(res))
'''


def write_fake_adapter(tmp_path: Path, mode: str = "normal") -> Path:
    path = tmp_path / "fake_worker.py"
    path.write_text(FAKE_TEMPLATE.replace("__MODE__", repr(mode)), encoding="utf-8")
    return path


def isolate_args(adapter: Path, *extra: object) -> list[object]:
    return [
        "isolate",
        READ_PDF,
        "--python",
        sys.executable,
        "--adapter",
        adapter,
        *extra,
    ]


def run_log_lines(adapter: Path) -> int:
    log = adapter.with_suffix(".log")
    if not log.exists():
        return 0
    return len(log.read_text(encoding="utf-8").splitlines())


def test_verified_alignment_on_fixture() -> None:
    trace = load_trace(READ_PDF)

    alignment = verify_alignment(trace)

    assert alignment.verified is True
    assert alignment.errors == []
    assert sorted(alignment.splittable_chunks) == [0, 1, 2, 3]
    assert alignment.opaque_chunks == [4]
    assert alignment.terminal_chunk == 4
    assert alignment.nonterminal_tokens_mapped is True
    assert alignment.to_dict()["splittable_chunks"] == {
        "0": 2,
        "1": 8,
        "2": 8,
        "3": 8,
    }
    assert _tag_end_offsets(trace, VERIFIED_TOKEN_PIECES) == {
        20: ["</parameter>"],
        24: ["</function>"],
        26: ["</tool_call>"],
    }


def test_alignment_rejects_wrong_piece_mapping() -> None:
    trace = load_trace(READ_PDF)
    pieces = dict(VERIFIED_TOKEN_PIECES)
    pieces[16] = "2"

    alignment = verify_alignment(trace, pieces)

    assert alignment.verified is False
    assert alignment.nonterminal_tokens_mapped is False
    assert alignment.splittable_chunks.get(2) is None
    assert any("chunk 2" in error for error in alignment.errors)
    schedules = generate_schedules(trace, pieces=pieces)
    assert not any(schedule.kind == "fixed_width" for schedule in schedules)
    assert not any(schedule.kind == "tag_boundary" for schedule in schedules)
    assert any(schedule.kind == "merge" for schedule in schedules)
    assert any(schedule.kind == "split" for schedule in schedules)


def test_generated_schedules_preserve_tokens_text_request_and_terminal() -> None:
    trace = load_trace(READ_PDF)
    base_flat = flatten_token_stream(trace)

    schedules = generate_schedules(trace, seed=0)

    assert len(schedules) == 53
    assert schedules[0].schedule_id == "recorded"
    assert schedules[0].boundaries == [2, 10, 18, 26]
    assert schedules[0].changed_offsets == []
    assert schedules[1].schedule_id == "tag-20"
    assert schedules[1].kind == "tag_boundary"
    assert schedules[1].boundaries == [2, 10, 18, 20, 26]
    assert schedules[1].changed_offsets == [20]
    assert schedules[1].added_offsets == [20]
    assert schedules[1].removed_offsets == []
    assert "</parameter>" in schedules[1].label
    assert schedules[1].chunks[3].text == "parameter>"
    assert schedules[1].chunks[4].text == "\n</function>\n</tool_call>"
    assert schedules[1].chunks[4].ids == [198, 510, 1628, 29, 198, 248059]

    kinds = {kind: 0 for kind in ("recorded", "tag_boundary", "split", "merge", "fixed_width", "irregular")}
    for schedule in schedules:
        kinds[schedule.kind] += 1
        flat = flatten_token_stream(schedule.trace)
        assert flat["ids"] == base_flat["ids"], schedule.schedule_id
        assert flat["text"] == base_flat["text"], schedule.schedule_id
        assert flat["request"] == base_flat["request"], schedule.schedule_id
        assert schedule.chunks[-1].text == ""
        assert schedule.chunks[-1].ids == [248046]
        assert schedule.chunks[-1].finished is True
        assert compare_inputs(trace, schedule.trace)["identical"] is True
        assert schedule.boundaries == sorted(set(schedule.boundaries))
    assert kinds == {
        "recorded": 1,
        "tag_boundary": 7,
        "split": 15,
        "merge": 7,
        "fixed_width": 7,
        "irregular": 16,
    }


def test_generate_schedules_respects_limit_and_seed() -> None:
    trace = load_trace(READ_PDF)

    limited = generate_schedules(trace, limit=5, seed=0)
    assert [schedule.schedule_id for schedule in limited] == [
        "recorded",
        "tag-20",
        "tag-19",
        "tag-21",
        "tag-22",
    ]

    first = generate_schedules(trace, seed=7)
    second = generate_schedules(trace, seed=7)
    irregular_first = [s for s in first if s.kind == "irregular"]
    irregular_second = [s for s in second if s.kind == "irregular"]
    assert [s.boundaries for s in irregular_first] == [
        s.boundaries for s in irregular_second
    ]
    assert all(s.seed == 7 for s in irregular_first)
    other_seed = generate_schedules(trace, seed=8)
    assert [s.boundaries for s in irregular_first] != [
        s.boundaries for s in other_seed if s.kind == "irregular"
    ]


def test_fixed_width_and_merge_boundaries() -> None:
    trace = load_trace(READ_PDF)

    schedules = {s.schedule_id: s for s in generate_schedules(trace, seed=0)}

    assert schedules["width-1"].boundaries == list(range(1, 27))
    assert len(schedules["width-1"].chunks) == 27
    assert schedules["width-13"].boundaries == [13, 26]
    assert len(schedules["width-13"].chunks) == 3
    assert schedules["width-64"].boundaries == [26] if "width-64" in schedules else True
    # width 64 collapses to the same grouping as removing every recorded boundary.
    assert "width-64" not in schedules
    assert schedules["merge-2-10-18"].boundaries == [26]
    assert len(schedules["merge-2-10-18"].chunks) == 2
    assert schedules["merge-2"].boundaries == [10, 18, 26]
    assert schedules["merge-2"].distance == 1
    assert schedules["merge-2"].removed_offsets == [2]
    assert recorded_schedule(trace).boundaries == [2, 10, 18, 26]


def test_search_finds_stable_passing_and_failing_pair(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "normal")

    proc = run_cli(*isolate_args(adapter, "--budget", "8", "--json"))

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    result = json.loads(proc.stdout)
    assert result["command"] == "isolate"
    assert result["status"] == "found"
    assert result["exit_code"] == 0
    assert result["error"] is None
    assert result["trial_budget"] == 8
    assert result["trials_run"] == 8
    assert result["cache_hits"] == 0
    assert result["seed"] == 0
    assert result["fingerprint"]["vllm_commit"] == "f" * 40
    assert result["alignment"]["verified"] is True
    assert len(result["trials"]) == 8
    assert result["baseline"]["schedule_id"] == "recorded"
    assert result["baseline"]["outcome"] == "fail"
    assert result["baseline"]["findings"] == ["INVALID_ARGUMENT_JSON"]

    pair = result["pair"]
    assert pair["passing"]["schedule_id"] == "tag-20"
    assert pair["passing"]["kind"] == "tag_boundary"
    assert pair["passing"]["outcome"] == "pass"
    assert pair["failing"]["outcome"] == "fail"
    assert pair["distance"] == 1
    assert pair["changed_offsets"] == [20]
    assert pair["added_offsets"] == [20]
    assert pair["removed_offsets"] == []
    assert pair["identical_inputs"] is True
    assert pair["identical_token_ids"] is True
    assert pair["identical_text"] is True
    assert pair["identical_request"] is True
    assert pair["failing_arguments"] == '{"page": 1'
    assert pair["passing_arguments"] == '{"page": 1}'
    assert pair["stable"] is True
    stability = pair["stability"]
    assert stability["runs"] == 3
    assert len(stability["observations"]) == 3
    assert all(
        obs["failing_matches"] and obs["passing_matches"]
        for obs in stability["observations"]
    )


def test_isolate_human_output(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "normal")

    proc = run_cli(*isolate_args(adapter, "--budget", "2", "--stability-runs", "1"))

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    out = proc.stdout
    assert "Isolate:" in out
    assert "Baseline (recorded): outcome=fail" in out
    assert 'arguments (raw): {"page": 1' in out
    assert "Changed offsets: added=[20] removed=[] (distance 1)" in out
    assert "Inputs identical: True" in out
    assert "Passing: split at token offset 20 near </parameter>" in out
    assert 'final arguments: {"page": 1}' in out
    assert "Stability: 1/1" in out
    assert "Result: FOUND" in out


def test_isolate_reports_original_not_reproduced(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "always_pass")

    proc = run_cli(*isolate_args(adapter, "--budget", "5", "--json"))

    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["status"] == "inconclusive"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "ORIGINAL_NOT_REPRODUCED"
    assert result["pair"] is None
    assert result["trials_run"] == 1
    assert len(result["trials"]) == 1
    assert result["baseline"]["outcome"] == "pass"
    assert result["trials_run"] == 1
    assert run_log_lines(adapter) == 1

    human = run_cli(*isolate_args(adapter, "--budget", "5"))
    assert human.returncode == 2
    assert "Result: INCONCLUSIVE" in human.stdout
    assert "ORIGINAL_NOT_REPRODUCED" in human.stderr


def test_isolate_reports_inconclusive_search_when_no_passing_pair(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "never_pass")

    proc = run_cli(*isolate_args(adapter, "--budget", "5", "--json"))

    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["status"] == "inconclusive"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "INCONCLUSIVE_SEARCH"
    assert result["pair"] is None
    assert result["trial_budget"] == 5
    assert result["trials_run"] == 5
    assert len(result["trials"]) == 5
    assert {trial["outcome"] for trial in result["trials"]} == {"fail"}
    assert result["error"]["details"] == {
        "trial_budget": 5,
        "trials_run": 5,
        "seed": 0,
    }


def test_isolate_budget_one_stops_after_baseline(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "normal")

    proc = run_cli(*isolate_args(adapter, "--budget", "1", "--json"))

    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["status"] == "inconclusive"
    assert result["error"]["code"] == "INCONCLUSIVE_SEARCH"
    assert result["trials_run"] == 1
    assert result["pair"] is None
    assert run_log_lines(adapter) == 1


def test_isolate_reports_unstable_pair(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "unstable")

    proc = run_cli(
        *isolate_args(adapter, "--budget", "4", "--stability-runs", "3", "--json")
    )

    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["status"] == "inconclusive"
    assert result["error"]["code"] == "UNSTABLE_PAIR"
    pair = result["pair"]
    assert pair is not None
    assert pair["stable"] is False
    assert pair["passing_arguments"] == '{"page": 1}'
    observations = pair["stability"]["observations"]
    assert len(observations) == 3
    assert all(obs["failing_matches"] is True for obs in observations)
    assert all(obs["passing_matches"] is False for obs in observations)
    assert all(obs["passing_arguments"] == '{"page": 2}' for obs in observations)


def test_isolate_cache_skips_recomputing_candidate_sweep(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "normal")
    cache = tmp_path / "cache.json"

    first = run_cli(
        *isolate_args(
            adapter,
            "--budget",
            "6",
            "--stability-runs",
            "1",
            "--cache",
            cache,
            "--json",
        )
    )
    assert first.returncode == 0, first.stderr
    first_result = json.loads(first.stdout)
    assert first_result["cache_hits"] == 0
    assert first_result["trials_run"] == 6
    assert run_log_lines(adapter) == 1 + 1 + 1  # baseline + sweep + 1 stability run
    cache_data = json.loads(cache.read_text(encoding="utf-8"))
    assert len(cache_data["entries"]) == 5

    second = run_cli(
        *isolate_args(
            adapter,
            "--budget",
            "6",
            "--stability-runs",
            "1",
            "--cache",
            cache,
            "--json",
        )
    )
    assert second.returncode == 0, second.stderr
    second_result = json.loads(second.stdout)
    assert second_result["cache_hits"] == 5
    assert second_result["trials_run"] == 6
    assert second_result["pair"]["passing"]["schedule_id"] == (
        first_result["pair"]["passing"]["schedule_id"]
    )
    # Second run adds only baseline + 1 stability process; the sweep is cached.
    assert run_log_lines(adapter) == 5


def test_isolate_save_writes_full_result(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "normal")
    save = tmp_path / "isolate.json"

    proc = run_cli(
        *isolate_args(adapter, "--budget", "2", "--stability-runs", "1", "--save", save, "--json")
    )

    assert proc.returncode == 0
    result = json.loads(proc.stdout)
    saved = json.loads(save.read_text(encoding="utf-8"))
    assert saved == result
    assert saved["saved"] == str(save)
    assert saved["pair"]["passing"]["schedule_id"] == "tag-20"


def test_isolate_errors_and_argument_validation(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "normal")

    unavailable = run_cli(
        "isolate",
        READ_PDF,
        "--python",
        "/nonexistent/python",
        "--adapter",
        "/nonexistent/adapter.py",
        "--json",
    )
    assert unavailable.returncode == 2
    assert unavailable.stderr != ""
    result = json.loads(unavailable.stdout)
    assert result["command"] == "isolate"
    assert result["status"] == "error"
    assert result["error"]["code"] == "ADAPTER_UNAVAILABLE"
    assert result["pair"] is None

    data = load_fixture()
    data["observed"][0]["index"] = -1
    bad_trace = write_json(tmp_path / "bad.json", data)
    invalid = run_cli(
        "isolate",
        bad_trace,
        "--python",
        sys.executable,
        "--adapter",
        adapter,
        "--json",
    )
    assert invalid.returncode == 2
    assert json.loads(invalid.stdout)["error"]["code"] == "INVALID_TRACE"

    zero_budget = run_cli(*isolate_args(adapter, "--budget", "0", "--json"))
    assert zero_budget.returncode == 2
    assert zero_budget.stdout == ""

    zero_stability = run_cli(*isolate_args(adapter, "--stability-runs", "0", "--json"))
    assert zero_stability.returncode == 2
    assert zero_stability.stdout == ""

    missing = run_cli("isolate", READ_PDF, "--json")
    assert missing.returncode == 2
    assert missing.stdout == ""


def test_isolate_trace_without_observed_still_works(tmp_path) -> None:
    adapter = write_fake_adapter(tmp_path, "normal")
    data = load_fixture()
    data["observed"] = None
    data["kind"] = "synthetic"
    trace_path = write_json(tmp_path / "no-observed.json", data)

    proc = run_cli(
        "isolate",
        trace_path,
        "--python",
        sys.executable,
        "--adapter",
        adapter,
        "--budget",
        "2",
        "--stability-runs",
        "1",
        "--json",
    )

    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["status"] == "found"
    assert result["pair"]["passing"]["schedule_id"] == "tag-20"
