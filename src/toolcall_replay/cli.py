"""Command-line interface for toolcall-replay."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .compare import (
    RESULT_SCHEMA_VERSION,
    TOOL_NAME,
    compare_replays,
    error_result,
    inspect_trace,
    trace_meta,
)
from .export import ExportError, export_bundle
from .report import ViewerError, generate_viewer
from .schedules import search_boundary_pair
from .runner import (
    MAX_TIMEOUT_SECONDS,
    WorkerError,
    build_probe_payload,
    normalize_events,
    run_worker,
)
from .trace import TraceError, load_trace

PROG = "toolcall-replay"


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid timeout value: {value!r}") from None
    if not math.isfinite(seconds) or seconds <= 0 or seconds > MAX_TIMEOUT_SECONDS:
        raise argparse.ArgumentTypeError(
            "timeout must be a positive finite number of seconds up to "
            f"{MAX_TIMEOUT_SECONDS:g}"
        )
    return seconds


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Inspect captured streaming tool-call parser traces offline. "
            "Trace files are data only; no tools are executed."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="evaluate the recorded fragments in a trace file",
        description=(
            "Validate a v1 trace file and evaluate its recorded tool-call "
            "fragments against the request schema and expected calls."
        ),
    )
    inspect_parser.add_argument("trace", help="path to a v1 trace JSON file")
    inspect_parser.add_argument(
        "--json",
        action="store_true",
        help="emit exactly one JSON result on stdout",
    )

    replay_parser = subparsers.add_parser(
        "replay",
        help="replay a trace through an isolated parser worker",
        description=(
            "Send only the trace inputs to a parser worker running in its own "
            "Python environment, then evaluate the emitted events as replayed "
            "evidence. Adapter and worker failures exit 2; parser exceptions "
            "exit 1."
        ),
    )
    replay_parser.add_argument("trace", help="path to a v1 trace JSON file")
    replay_parser.add_argument(
        "--python",
        required=True,
        help="Python executable of the isolated parser environment",
    )
    replay_parser.add_argument(
        "--adapter",
        required=True,
        help="path to the adapter worker script for that parser interface",
    )
    replay_parser.add_argument(
        "--timeout",
        type=_positive_seconds,
        default=120.0,
        help="worker timeout in seconds (default: 120)",
    )
    replay_parser.add_argument(
        "--json",
        action="store_true",
        help="emit exactly one JSON result on stdout",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="replay a trace against two configured workers and compare the runs",
        description=(
            "Replay one trace (or two trace schedules) through two isolated "
            "worker configurations, then report the first step where emissions "
            "differ and compare the complete final calls. Exit 0 when the final "
            "calls and findings are equivalent, 1 when they differ, 2 on "
            "invalid input, adapter failure or incomplete replay."
        ),
    )
    compare_parser.add_argument("trace", help="path to a v1 trace JSON file")
    compare_parser.add_argument(
        "--left-python", required=True, help="Python executable for the left build"
    )
    compare_parser.add_argument(
        "--left-adapter", required=True, help="adapter script for the left build"
    )
    compare_parser.add_argument(
        "--right-python", required=True, help="Python executable for the right build"
    )
    compare_parser.add_argument(
        "--right-adapter", required=True, help="adapter script for the right build"
    )
    compare_parser.add_argument("--left-name", default="left", help="label for the left build")
    compare_parser.add_argument("--right-name", default="right", help="label for the right build")
    compare_parser.add_argument(
        "--left-trace", help="optional trace/schedule override for the left build"
    )
    compare_parser.add_argument(
        "--right-trace", help="optional trace/schedule override for the right build"
    )
    compare_parser.add_argument(
        "--timeout",
        type=_positive_seconds,
        default=120.0,
        help="worker timeout in seconds (default: 120)",
    )
    compare_parser.add_argument(
        "--save-dir",
        help="directory to save raw left.json, right.json and comparison.json",
    )
    compare_parser.add_argument(
        "--json",
        action="store_true",
        help="emit exactly one JSON result on stdout",
    )

    isolate_parser = subparsers.add_parser(
        "isolate",
        help="find a passing and failing grouping of the same tokens",
        description=(
            "Replay the recorded schedule, then search verified regroupings of "
            "the same token IDs and text for a stable passing control against "
            "the reproduced failing grouping. Reports an inconclusive search "
            "when the failure is not reproduced or no passing pair is found."
        ),
    )
    isolate_parser.add_argument("trace", help="path to a v1 trace JSON file")
    isolate_parser.add_argument(
        "--python", required=True, help="Python executable of the parser environment"
    )
    isolate_parser.add_argument(
        "--adapter", required=True, help="path to the adapter worker script"
    )
    isolate_parser.add_argument(
        "--budget",
        type=_positive_int,
        default=96,
        help="maximum number of schedules to try, including the recorded one (default: 96)",
    )
    isolate_parser.add_argument(
        "--seed", type=int, default=0, help="seed for irregular groupings (default: 0)"
    )
    isolate_parser.add_argument(
        "--stability-runs",
        type=_positive_int,
        default=3,
        help="fresh-state re-runs of the pair before calling it stable (default: 3)",
    )
    isolate_parser.add_argument(
        "--timeout",
        type=_positive_seconds,
        default=300.0,
        help="worker timeout in seconds per process (default: 300)",
    )
    isolate_parser.add_argument(
        "--cache", help="optional JSON file caching trial results by input, adapter and schedule"
    )
    isolate_parser.add_argument(
        "--save", help="optional path to save the full JSON result"
    )
    isolate_parser.add_argument(
        "--json",
        action="store_true",
        help="emit exactly one JSON result on stdout",
    )

    export_parser = subparsers.add_parser(
        "export",
        help="generate a standalone pytest regression and Markdown report",
        description=(
            "Export a small directory containing test_repro.py, fixture.json and "
            "report.md (plus the pinned environment lock when supplied). The "
            "generated test runs with pytest inside either supported vLLM parser "
            "environment without the debugger, a server, credentials or weights."
        ),
    )
    export_parser.add_argument("trace", help="path to a v1 trace JSON file")
    export_parser.add_argument(
        "--out", required=True, help="directory to write the exported bundle into"
    )
    export_parser.add_argument(
        "--isolate",
        help="optional saved JSON result from `toolcall-replay isolate` to include in the report",
    )
    export_parser.add_argument(
        "--compare",
        help="optional saved JSON result from `toolcall-replay compare` to include in the report",
    )
    export_parser.add_argument(
        "--lock",
        help="optional pinned requirements.lock to copy into the exported directory",
    )
    export_parser.add_argument(
        "--json",
        action="store_true",
        help="emit exactly one JSON result on stdout",
    )

    visualize_parser = subparsers.add_parser(
        "visualize",
        help="build a self-contained offline HTML viewer from saved results",
        description=(
            "Generate one self-contained HTML file from a saved isolate result "
            "(and optionally a compare result and exported bundle). Open it "
            "offline in a browser; no server, network or external assets are used."
        ),
    )
    visualize_parser.add_argument(
        "--isolate", required=True, help="saved JSON result from `toolcall-replay isolate`"
    )
    visualize_parser.add_argument(
        "--out", required=True, help="path of the HTML file to write"
    )
    visualize_parser.add_argument(
        "--compare", help="optional saved JSON result from `toolcall-replay compare`"
    )
    visualize_parser.add_argument(
        "--export",
        dest="export_dir",
        help="optional exported bundle directory (test_repro.py, report.md, fixture.json, requirements.lock)",
    )
    visualize_parser.add_argument(
        "--json",
        action="store_true",
        help="emit exactly one JSON result on stdout",
    )
    return parser


def _escaped(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _evidence_detail(evidence: str) -> str:
    if evidence == "recorded":
        return "observed fragments read from disk; no parser was executed"
    if evidence == "synthetic":
        return "hand-written synthetic fragments; no parser was executed"
    if evidence == "replayed":
        return "events emitted by a parser run in this invocation"
    return (
        "no observed layer; insufficient evidence to identify the failing "
        "component"
    )


def _format_call(call: dict) -> list[str]:
    name = call["name"] if call["name"] is not None else "<missing name>"
    lines = [f"Call {call['index']}: {name}"]

    if call["name_fragments"]:
        fragments = ", ".join(
            f"step {fragment['step']}: {_escaped(fragment['text'])}"
            for fragment in call["name_fragments"]
        )
        lines.append(f"  name fragments: {fragments}")
    else:
        lines.append("  name fragments: none")

    if call["argument_fragments"]:
        fragments = ", ".join(
            f"step {fragment['step']}: {_escaped(fragment['text'])}"
            for fragment in call["argument_fragments"]
        )
        lines.append(f"  argument fragments: {fragments}")
    else:
        lines.append("  argument fragments: none")

    if call["arguments"] is None:
        lines.append("  arguments (raw): <absent>")
    else:
        lines.append(f"  arguments (raw): {call['arguments']}")
        lines.append(f"  arguments (escaped): {_escaped(call['arguments'])}")

    json_info = call["json"]
    if call["checks"]["json"] == "skipped":
        reason = json_info.get("reason") or "skipped"
        lines.append(f"  JSON: SKIPPED ({reason})")
    elif json_info["valid"]:
        decoded = json.dumps(json_info["value"], ensure_ascii=False)
        lines.append(f"  JSON: PASS — decoded: {decoded}")
    else:
        lines.append(f"  JSON: FAIL — {json_info['error']}")
        if json_info.get("hint"):
            lines.append(f"    hint: {json_info['hint']}")

    schema = call["schema"]
    if call["checks"]["schema"] == "skipped":
        detail = schema.get("reason") or "skipped"
        lines.append(f"  Schema: SKIPPED — {detail}")
    elif call["checks"]["schema"] == "pass":
        lines.append(
            f"  Schema: PASS — validated against {schema.get('tool')}.parameters"
        )
    else:
        detail = schema.get("reason") or "; ".join(
            f"{error['path']}: {error['message']}"
            for error in schema.get("errors", [])
        )
        lines.append(f"  Schema: FAIL — {detail}")

    if call.get("expected") is not None:
        expected = call["expected"]
        if "arguments" in expected:
            expected_args = json.dumps(expected["arguments"], ensure_ascii=False)
            lines.append(f"  Expected: {expected_args}")
        else:
            lines.append("  Expected: <name only; no expected arguments>")

    expected_values = call["expected_values"]
    if call["checks"]["expected_values"] == "skipped":
        reason = expected_values.get("reason") or "skipped"
        lines.append(f"  Expected values: SKIPPED — {reason}")
    elif call["checks"]["expected_values"] == "pass":
        lines.append("  Expected values: PASS")
    else:
        lines.append("  Expected values: FAIL")
    return lines


def format_human(result: dict) -> str:
    trace = result["trace"]
    lines: list[str] = [f"Trace: {trace.get('path')}"]
    if trace.get("source"):
        lines.append(f"Source: {trace['source']}")
    if trace.get("kind"):
        engine = trace.get("engine") or {}
        version = engine.get("reported_version") or "unknown"
        lines.append(
            f"Kind: {trace['kind']} | Engine: {engine.get('name', '?')} "
            f"{version} (parser: {engine.get('parser', '?')})"
        )
    lines.append(
        f"Evidence: {result['evidence']} ({_evidence_detail(result['evidence'])})"
    )

    replay = result.get("replay")
    if isinstance(replay, dict):
        lines.append(
            f"Replay: adapter={replay.get('adapter')} "
            f"interface={replay.get('interface')} "
            f"parser={replay.get('parser')} "
            f"finish_status={replay.get('finish_status')}"
        )
        fingerprint = replay.get("fingerprint")
        if isinstance(fingerprint, dict):
            lines.append(
                f"Replay environment: vllm {fingerprint.get('vllm_version')} "
                f"(commit {fingerprint.get('vllm_commit')}, "
                f"python {fingerprint.get('python')}, "
                f"{fingerprint.get('platform')})"
            )
        match = replay.get("recorded_observation_match")
        match_text = (
            "not recorded"
            if match is None
            else ("match" if match is True else "MISMATCH")
        )
        lines.append(f"Recorded observation: {match_text}")

    checks = result.get("checks") or {}
    completion = checks.get("completion")
    if completion is not None:
        state = "complete" if completion["status"] == "pass" else "INCOMPLETE"
        lines.append(
            f"Completion: {state} ({trace.get('steps', '?')} steps)"
        )

    if result.get("calls"):
        lines.append("")
        for index, call in enumerate(result["calls"]):
            if index:
                lines.append("")
            lines.extend(_format_call(call))

    if checks:
        order = [
            "completion",
            "tool_count",
            "names",
            "json",
            "schema",
            "expected_values",
        ]
        summary = " ".join(
            f"{name}={checks[name]['status'].upper()}"
            for name in order
            if name in checks
        )
        lines.append("")
        lines.append(f"Checks: {summary}")

    findings = result.get("findings") or []
    lines.append("")
    lines.append(f"Findings ({len(findings)}):")
    if not findings:
        lines.append("  none")
    for finding in findings:
        where = []
        if finding.get("index") is not None:
            where.append(f"call {finding['index']}")
        if finding.get("step") is not None:
            where.append(f"step {finding['step']}")
        suffix = f" ({', '.join(where)})" if where else ""
        lines.append(
            f"  [{finding['code']}]{suffix}: {finding['message']}"
        )
        details = finding.get("details") or {}
        if finding["code"] == "INVALID_ARGUMENT_JSON":
            raw = details.get("arguments")
            if raw is not None:
                lines.append(f"      arguments (raw): {raw}")
                lines.append(f"      arguments (escaped): {_escaped(raw)}")
            if details.get("hint"):
                lines.append(f"      hint: {details['hint']}")
        elif finding["code"] == "SCHEMA_MISMATCH":
            for error in details.get("errors", []):
                lines.append(f"      {error.get('path')}: {error.get('message')}")
        elif finding["code"] == "EXPECTED_VALUE_MISMATCH":
            for diff in details.get("diffs", []):
                lines.append(
                    f"      {diff['path']}: expected "
                    f"{json.dumps(diff['expected'], ensure_ascii=False)} "
                    f"({diff['expected_type']}), got "
                    f"{json.dumps(diff['actual'], ensure_ascii=False)} "
                    f"({diff['actual_type']}) [{diff['kind']}]"
                )

    error = result.get("error")
    lines.append("")
    status = result["status"]
    if status == "pass":
        lines.append("Result: PASS — specified checks passed (exit 0)")
    elif status == "fail":
        lines.append("Result: FAIL — reproduced mismatch (exit 1)")
    elif status == "incomplete":
        lines.append("Result: INCOMPLETE — evaluation incomplete (exit 2)")
        if error:
            lines.append(f"  {error['code']}: {error['message']}")
    elif status == "error":
        lines.append("Result: ERROR — adapter or worker failure (exit 2)")
        if error:
            lines.append(f"  {error['code']}: {error['message']}")
    else:
        lines.append("Result: INVALID — trace could not be evaluated (exit 2)")
        if error:
            lines.append(f"  {error['code']}: {error['message']}")
    return "\n".join(lines)


def _write_stdout(text: str) -> None:
    data = text.encode("utf-8", errors="backslashreplace")
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        sys.stdout.flush()
        buffer.write(data)
        buffer.flush()
    else:
        sys.stdout.write(data.decode("utf-8"))


def _write_json(result: dict) -> None:
    _write_stdout(json.dumps(result, ensure_ascii=True, allow_nan=False) + "\n")


def _run_inspect(args: argparse.Namespace) -> int:
    path = str(args.trace)
    try:
        trace = load_trace(path)
    except TraceError as exc:
        sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
        if args.json:
            _write_json(error_result(exc.to_dict(), path=path))
        return 2

    try:
        result = inspect_trace(trace, path=path)
    except Exception as exc:
        error = {
            "code": "EVALUATION_ERROR",
            "message": f"evaluation failed: {type(exc).__name__}: {exc}",
        }
        sys.stderr.write(f"{PROG}: {error['code']}: {error['message']}\n")
        if args.json:
            _write_json(error_result(error, path=path))
        return 2

    if args.json:
        _write_json(result)
    else:
        _write_stdout(format_human(result) + "\n")

    if result["status"] in ("incomplete", "invalid"):
        error = result.get("error") or {}
        sys.stderr.write(
            f"{PROG}: {error.get('code', 'ERROR')}: "
            f"{error.get('message', 'evaluation incomplete')}\n"
        )
    return int(result["exit_code"])


def _recorded_observation_match(
    trace: Any, events: Iterable[Mapping[str, Any]]
) -> bool | None:
    if trace.observed is None:
        return None
    event_list = list(events)
    if not all(isinstance(event, Mapping) for event in event_list):
        return None
    recorded = normalize_events(
        event.model_dump(exclude_none=True) for event in trace.observed
    )
    return normalize_events(event_list) == recorded


def _replay_metadata(
    run: Mapping[str, Any] | None,
    args: argparse.Namespace,
    trace: Any,
    *,
    include_match: bool = True,
) -> dict[str, Any] | None:
    if not isinstance(run, Mapping):
        return None
    events = run.get("events")
    event_list = events if isinstance(events, list) else []
    content_events = run.get("content_events")
    return {
        "adapter": run.get("adapter"),
        "interface": run.get("interface"),
        "parser": run.get("parser"),
        "finish_status": run.get("finish_status"),
        "fingerprint": run.get("fingerprint"),
        "events": event_list,
        "content_events": content_events if isinstance(content_events, list) else [],
        "recorded_observation_match": (
            _recorded_observation_match(trace, event_list) if include_match else None
        ),
        "invocation": {
            "python": str(args.python),
            "adapter": str(args.adapter),
            "timeout": args.timeout,
        },
    }


def _worker_failure_result(
    exc: WorkerError,
    trace: Any,
    path: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    details: dict[str, Any] = {}
    if exc.returncode is not None:
        details["returncode"] = exc.returncode
    if exc.stderr:
        details["stderr_tail"] = exc.stderr
    if isinstance(exc.result, dict) and isinstance(exc.result.get("error"), dict):
        details["worker_error"] = exc.result["error"]
    error: dict[str, Any] = {"code": exc.code, "message": exc.message}
    if details:
        error["details"] = details
    result = error_result(
        error,
        path=path,
        command="replay",
        status="error",
        exit_code=2,
        evidence="none",
        trace=trace_meta(trace, path, complete=trace.is_complete),
    )
    has_worker_metadata = isinstance(exc.result, dict) and any(
        key in exc.result
        for key in ("adapter", "interface", "parser", "fingerprint", "events")
    )
    result["replay"] = (
        _replay_metadata(exc.result, args, trace, include_match=False)
        if has_worker_metadata
        else None
    )
    return result


def _parser_exception_result(
    exc: WorkerError,
    trace: Any,
    path: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    run = exc.result if isinstance(exc.result, dict) else {}
    worker_error = run.get("error") if isinstance(run.get("error"), dict) else {}
    stage = str(worker_error.get("stage", "extract_tool_calls_streaming"))
    error_type = str(worker_error.get("type", "Exception"))
    error_message = str(worker_error.get("message", exc.message))
    step = worker_error.get("step") if type(worker_error.get("step")) is int else None
    details: dict[str, Any] = dict(worker_error)
    if exc.stderr:
        details["stderr_tail"] = exc.stderr
    message = f"parser raised {error_type} during {stage}"
    if step is not None:
        message += f" at step {step}"
    message += f": {error_message}"
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "command": "replay",
        "trace": trace_meta(trace, path, complete=trace.is_complete),
        "evidence": "replayed",
        "status": "fail",
        "exit_code": 1,
        "checks": {},
        "calls": [],
        "findings": [
            {
                "code": "PARSER_EXCEPTION",
                "severity": "error",
                "index": None,
                "step": step,
                "message": message,
                "details": details,
            }
        ],
        "error": None,
        "replay": _replay_metadata(run, args, trace),
    }


def _run_replay(args: argparse.Namespace) -> int:
    path = str(args.trace)
    try:
        trace = load_trace(path)
    except TraceError as exc:
        sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
        if args.json:
            result = error_result(exc.to_dict(), path=path, command="replay")
            result["replay"] = None
            _write_json(result)
        return 2

    payload = build_probe_payload(trace)
    try:
        run = run_worker(
            payload,
            python=args.python,
            adapter=args.adapter,
            timeout=args.timeout,
        )
    except WorkerError as exc:
        if exc.code == "PARSER_EXCEPTION":
            result = _parser_exception_result(exc, trace, path, args)
            if args.json:
                _write_json(result)
            else:
                _write_stdout(format_human(result) + "\n")
            return 1
        sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
        if args.json:
            _write_json(_worker_failure_result(exc, trace, path, args))
        return 2

    try:
        result = inspect_trace(
            trace,
            events=run["events"],
            evidence="replayed",
            path=path,
            command="replay",
            finish_status=run.get("finish_status"),
        )
    except Exception as exc:
        error = {
            "code": "EVALUATION_ERROR",
            "message": f"evaluation failed: {type(exc).__name__}: {exc}",
        }
        sys.stderr.write(f"{PROG}: {error['code']}: {error['message']}\n")
        if args.json:
            failed = error_result(
                error,
                path=path,
                command="replay",
                status="error",
                exit_code=2,
                trace=trace_meta(trace, path, complete=trace.is_complete),
            )
            failed["replay"] = None
            _write_json(failed)
        return 2

    result["replay"] = _replay_metadata(run, args, trace)
    if args.json:
        _write_json(result)
    else:
        _write_stdout(format_human(result) + "\n")

    if result["status"] in ("incomplete", "invalid", "error"):
        error = result.get("error") or {}
        sys.stderr.write(
            f"{PROG}: {error.get('code', 'ERROR')}: "
            f"{error.get('message', 'evaluation incomplete')}\n"
        )
    return int(result["exit_code"])


def _format_event_human(event: Mapping[str, Any]) -> str:
    parts = [f"step {event.get('step')}", f"index {event.get('index')}"]
    if event.get("id") is not None:
        parts.append(f"id={_escaped(str(event['id']))}")
    if event.get("name") is not None:
        parts.append(f"name={_escaped(str(event['name']))}")
    if event.get("arguments") is not None:
        parts.append(f"arguments={_escaped(str(event['arguments']))}")
    return " ".join(parts)


def _call_brief_human(call: Mapping[str, Any] | None) -> str:
    if call is None:
        return "<absent>"
    name = call.get("name")
    args = call.get("arguments")
    valid = call.get("json_valid")
    return (
        f"name={name!r} arguments={args!r} json_valid={valid} "
        f"value={json.dumps(call.get('value'), ensure_ascii=False)}"
    )


def format_compare_human(result: Mapping[str, Any]) -> str:
    left = result["left"]
    right = result["right"]
    inputs = result["inputs"]
    environments = result["environments"]
    emissions = result["emissions"]
    calls = result["calls"]
    verdict = result["verdict"]
    lines: list[str] = [
        f"Compare: {left['name']} vs {right['name']}",
        f"Left:  {left['name']} | status={left['result']['status']} | "
        f"findings={[f['code'] for f in left['result']['findings']]} | "
        f"commit={(left['replay'].get('fingerprint') or {}).get('vllm_commit')} | "
        f"adapter={left['replay'].get('adapter')}",
        f"Right: {right['name']} | status={right['result']['status']} | "
        f"findings={[f['code'] for f in right['result']['findings']]} | "
        f"commit={(right['replay'].get('fingerprint') or {}).get('vllm_commit')} | "
        f"adapter={right['replay'].get('adapter')}",
        f"Inputs identical: {str(inputs['identical']).lower()} "
        f"(left steps={inputs['left']['steps']}, right steps={inputs['right']['steps']}, "
        f"changed boundaries={inputs['changed_boundaries']})",
        f"Environments identical: {str(environments['identical']).lower()}",
    ]
    for diff in environments["differences"]:
        field = diff["field"]
        if field in ("adapter", "interface", "parser"):
            lines.append(
                f"  env {field}: left={diff['left']!r} right={diff['right']!r}"
            )
        else:
            lines.append(
                f"  env {field}: left={diff['left']!r} right={diff['right']!r}"
            )
    if emissions["differ"]:
        lines.append(f"First emission difference: step {emissions['first_diff_step']}")
        lines.append("  left:")
        for event in emissions["left_events"]:
            lines.append("    " + _format_event_human(event))
        lines.append("  right:")
        for event in emissions["right_events"]:
            lines.append("    " + _format_event_human(event))
    else:
        lines.append("First emission difference: none")
    lines.append(
        f"Final calls: raw_equal={str(calls['equal_raw']).lower()} "
        f"semantic_equal={str(calls['equal_semantic']).lower()}"
    )
    for call in calls["calls"]:
        lines.append(f"  call {call['index']} left:  {_call_brief_human(call['left'])}")
        lines.append(f"  call {call['index']} right: {_call_brief_human(call['right'])}")
    lines.append("")
    if result["status"] == "incomplete":
        error = result.get("error") or {}
        lines.append("Result: INCOMPLETE — evaluation incomplete (exit 2)")
        if error:
            lines.append(f"  {error.get('code')}: {error.get('message')}")
    elif verdict["equivalent"]:
        suffix = (
            " (emission timing differs only)"
            if verdict["timing_only_difference"]
            else ""
        )
        lines.append(f"Result: EQUIVALENT — final calls and findings match (exit 0){suffix}")
    else:
        lines.append("Result: DIFFERENT — replayed runs diverge (exit 1)")
    return "\n".join(lines)


def _compare_worker_failure_envelope(
    exc: WorkerError,
    *,
    side: str,
    base_trace: Any,
    base_path: str,
    left_run: Mapping[str, Any] | None,
    right_run: Mapping[str, Any] | None,
) -> dict[str, Any]:
    details: dict[str, Any] = {"side": side}
    if exc.returncode is not None:
        details["returncode"] = exc.returncode
    if exc.stderr:
        details["stderr_tail"] = exc.stderr
    if isinstance(exc.result, dict) and isinstance(exc.result.get("error"), dict):
        details["worker_error"] = exc.result["error"]
    error = {"code": exc.code, "message": exc.message, "details": details}
    envelope = error_result(
        error,
        path=base_path,
        command="compare",
        status="error",
        exit_code=2,
        evidence="none",
        trace=trace_meta(base_trace, base_path, complete=base_trace.is_complete),
    )
    envelope["left"] = left_run
    envelope["right"] = right_run
    return envelope


def _run_compare(args: argparse.Namespace) -> int:
    base_path = str(args.trace)
    left_path = str(args.left_trace or args.trace)
    right_path = str(args.right_trace or args.trace)
    cache: dict[str, Any] = {}

    def get_trace(path: str):
        if path not in cache:
            cache[path] = load_trace(path)
        return cache[path]

    try:
        base_trace = get_trace(base_path)
        left_trace = get_trace(left_path)
        right_trace = get_trace(right_path)
    except TraceError as exc:
        sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
        if args.json:
            result = error_result(exc.to_dict(), path=base_path, command="compare")
            result["left"] = None
            result["right"] = None
            _write_json(result)
        return 2

    runs: dict[str, dict[str, Any] | None] = {"left": None, "right": None}
    sides = [
        (
            "left",
            left_trace,
            left_path,
            args.left_python,
            args.left_adapter,
        ),
        (
            "right",
            right_trace,
            right_path,
            args.right_python,
            args.right_adapter,
        ),
    ]
    for side, trace, _path, python, adapter in sides:
        try:
            runs[side] = run_worker(
                build_probe_payload(trace),
                python=python,
                adapter=adapter,
                timeout=args.timeout,
            )
        except WorkerError as exc:
            sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
            if args.json:
                _write_json(
                    _compare_worker_failure_envelope(
                        exc,
                        side=side,
                        base_trace=base_trace,
                        base_path=base_path,
                        left_run=runs["left"],
                        right_run=runs["right"],
                    )
                )
            return 2

    left_run = runs["left"]
    right_run = runs["right"]
    assert left_run is not None and right_run is not None
    try:
        result = compare_replays(
            left_trace,
            left_run,
            right_trace,
            right_run,
            left_name=args.left_name,
            right_name=args.right_name,
            left_invocation={
                "python": str(args.left_python),
                "adapter": str(args.left_adapter),
                "timeout": args.timeout,
            },
            right_invocation={
                "python": str(args.right_python),
                "adapter": str(args.right_adapter),
                "timeout": args.timeout,
            },
            left_path=left_path,
            right_path=right_path,
        )
    except Exception as exc:
        error = {
            "code": "EVALUATION_ERROR",
            "message": f"comparison failed: {type(exc).__name__}: {exc}",
        }
        sys.stderr.write(f"{PROG}: {error['code']}: {error['message']}\n")
        if args.json:
            failed = error_result(
                error,
                path=base_path,
                command="compare",
                status="error",
                exit_code=2,
                trace=trace_meta(base_trace, base_path, complete=base_trace.is_complete),
            )
            failed["left"] = None
            failed["right"] = None
            _write_json(failed)
        return 2

    if args.save_dir:
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        saved = {
            "dir": str(args.save_dir),
            "left": "left.json",
            "right": "right.json",
            "comparison": "comparison.json",
        }
        result["saved"] = saved
        (save_dir / "left.json").write_text(
            json.dumps(left_run, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (save_dir / "right.json").write_text(
            json.dumps(right_run, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (save_dir / "comparison.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    if args.json:
        _write_json(result)
    else:
        _write_stdout(format_compare_human(result) + "\n")

    if result["status"] in ("incomplete", "invalid", "error"):
        error = result.get("error") or {}
        sys.stderr.write(
            f"{PROG}: {error.get('code', 'ERROR')}: "
            f"{error.get('message', 'comparison incomplete')}\n"
        )
    return int(result["exit_code"])


def format_isolate_human(result: Mapping[str, Any]) -> str:
    baseline = result.get("baseline") or {}
    pair = result.get("pair")
    lines: list[str] = [
        f"Isolate: {result.get('trace', {}).get('path') or result.get('trace', {}).get('source') or '<trace>'}",
        f"Status: {result['status']}",
        f"Trials: {result.get('trials_run', 0)} run "
        f"(budget {result.get('trial_budget')}, seed {result.get('seed')}, "
        f"cache hits {result.get('cache_hits', 0)})",
    ]
    if baseline:
        args = None
        if baseline.get("calls"):
            args = baseline["calls"][0].get("arguments")
        lines.append(
            f"Baseline (recorded): outcome={baseline.get('outcome')} "
            f"status={baseline.get('status')} findings={baseline.get('findings')}"
        )
        lines.append(f"  arguments (raw): {args}")
        lines.append(
            "  events: "
            + (
                "; ".join(_format_event_human(e) for e in baseline.get("events", []))
                or "none"
            )
        )
    alignment = result.get("alignment") or {}
    if alignment:
        lines.append(
            f"Token alignment: verified={alignment.get('verified')} "
            f"pieces={alignment.get('piece_count')} "
            f"splittable_chunks={alignment.get('splittable_chunks')}"
        )
    if isinstance(pair, Mapping):
        lines.append("")
        lines.append(
            f"Changed offsets: added={pair.get('added_offsets')} "
            f"removed={pair.get('removed_offsets')} "
            f"(distance {pair.get('distance')})"
        )
        lines.append(
            f"Inputs identical: {pair.get('identical_inputs')} "
            f"(token_ids={pair.get('identical_token_ids')}, "
            f"text={pair.get('identical_text')}, "
            f"request={pair.get('identical_request')})"
        )
        for role in ("failing", "passing"):
            entry = pair.get(role) or {}
            lines.append(
                f"{role.capitalize()}: {entry.get('label')} | steps={entry.get('steps')} "
                f"boundaries={entry.get('boundaries')}"
            )
            for event in entry.get("events", []):
                lines.append("  " + _format_event_human(event))
            lines.append(f"  final arguments: {pair.get(f'{role}_arguments')}")
            lines.append(f"  findings: {entry.get('findings')}")
        stability = pair.get("stability") or {}
        observations = stability.get("observations") or []
        matched = sum(
            1
            for obs in observations
            if obs.get("failing_matches") and obs.get("passing_matches")
        )
        lines.append(
            f"Stability: {matched}/{stability.get('runs')} fresh-state runs match "
            f"-> {'STABLE' if pair.get('stable') else 'NOT STABLE'}"
        )
    error = result.get("error")
    lines.append("")
    if result["status"] == "found":
        lines.append("Result: FOUND — stable passing/failing pair (exit 0)")
    else:
        lines.append(
            f"Result: {result['status'].upper()} — no stable pair established (exit 2)"
        )
        if error:
            lines.append(f"  {error.get('code')}: {error.get('message')}")
    return "\n".join(lines)


def _run_isolate(args: argparse.Namespace) -> int:
    path = str(args.trace)
    try:
        trace = load_trace(path)
    except TraceError as exc:
        sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
        if args.json:
            result = error_result(exc.to_dict(), path=path, command="isolate")
            _write_json(result)
        return 2

    try:
        result = search_boundary_pair(
            trace,
            python=args.python,
            adapter=args.adapter,
            budget=args.budget,
            seed=args.seed,
            timeout=args.timeout,
            stability_runs=args.stability_runs,
            cache_path=args.cache,
            path=path,
        )
    except WorkerError as exc:
        details: dict[str, Any] = {}
        if exc.returncode is not None:
            details["returncode"] = exc.returncode
        if exc.stderr:
            details["stderr_tail"] = exc.stderr
        if isinstance(exc.result, dict) and isinstance(exc.result.get("error"), dict):
            details["worker_error"] = exc.result["error"]
        error: dict[str, Any] = {"code": exc.code, "message": exc.message}
        if details:
            error["details"] = details
        sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
        if args.json:
            failed = error_result(
                error,
                path=path,
                command="isolate",
                status="error",
                exit_code=2,
                evidence="none",
                trace=trace_meta(trace, path, complete=trace.is_complete),
            )
            failed.update(
                {
                    "baseline": None,
                    "pair": None,
                    "trials": [],
                    "trial_budget": args.budget,
                    "seed": args.seed,
                }
            )
            _write_json(failed)
        return 2
    except Exception as exc:
        error = {
            "code": "EVALUATION_ERROR",
            "message": f"search failed: {type(exc).__name__}: {exc}",
        }
        sys.stderr.write(f"{PROG}: {error['code']}: {error['message']}\n")
        if args.json:
            failed = error_result(
                error,
                path=path,
                command="isolate",
                status="error",
                exit_code=2,
                trace=trace_meta(trace, path, complete=trace.is_complete),
            )
            failed.update(
                {
                    "baseline": None,
                    "pair": None,
                    "trials": [],
                    "trial_budget": args.budget,
                    "seed": args.seed,
                }
            )
            _write_json(failed)
        return 2

    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        result["saved"] = str(args.save)
        save_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    if args.json:
        _write_json(result)
    else:
        _write_stdout(format_isolate_human(result) + "\n")

    if result["status"] in ("inconclusive", "invalid", "error"):
        error = result.get("error") or {}
        sys.stderr.write(
            f"{PROG}: {error.get('code', 'ERROR')}: "
            f"{error.get('message', 'search incomplete')}\n"
        )
    return int(result["exit_code"])


def _load_export_input(path: str, option: str, expected_command: str) -> dict[str, Any]:
    input_path = Path(path)
    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(
            "EXPORT_INPUT_INVALID",
            f"could not read {option} JSON {_display_path(input_path)}: {exc}",
        ) from None
    if not isinstance(data, dict):
        raise ExportError(
            "EXPORT_INPUT_INVALID",
            f"{option} JSON must be an object",
        )
    command = data.get("command")
    if command != expected_command:
        raise ExportError(
            "EXPORT_INPUT_INVALID",
            f"{option} JSON is not a `{expected_command}` result "
            f"(command={command!r})",
        )
    return data


def _display_path(value: Any) -> str:
    if value is None:
        return "<none>"
    text = str(value)
    path = Path(text)
    return path.name if path.is_absolute() else text


def format_export_human(result: Mapping[str, Any]) -> str:
    expected = (result.get("expected") or {}).get("calls") or []
    lines = [
        f"Exported regression bundle to {result.get('out_dir')}",
        f"Files: {', '.join(result.get('files') or [])}",
        f"Trace: {_display_path((result.get('trace') or {}).get('path'))}",
    ]
    for call in expected:
        lines.append(
            f"Expected: call {call.get('index')} {call.get('name')!r} "
            f"{json.dumps(call.get('arguments'), ensure_ascii=False)} "
            f"(required keys {call.get('required_keys')}, types {call.get('argument_types')})"
        )
    lines.append(
        "Run with pytest inside a pinned parser environment: "
        "`pytest -q test_repro.py` from the exported directory."
    )
    return "\n".join(lines)


def _run_export(args: argparse.Namespace) -> int:
    path = str(args.trace)
    try:
        trace = load_trace(path)
    except TraceError as exc:
        sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
        if args.json:
            _write_json(error_result(exc.to_dict(), path=_display_path(path), command="export"))
        return 2

    try:
        isolate = (
            _load_export_input(args.isolate, "--isolate", "isolate")
            if args.isolate
            else None
        )
        compare = (
            _load_export_input(args.compare, "--compare", "compare")
            if args.compare
            else None
        )
        result = export_bundle(
            trace,
            args.out,
            trace_path=path,
            isolate=isolate,
            compare=compare,
            lock_path=args.lock,
            out_display=_display_path(args.out),
        )
    except ExportError as exc:
        sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
        if args.json:
            _write_json(
                error_result(
                    exc.to_dict(),
                    path=_display_path(path),
                    command="export",
                    status="error",
                    exit_code=2,
                    trace=trace_meta(
                        trace, _display_path(path), complete=trace.is_complete
                    ),
                )
            )
        return 2

    if args.json:
        _write_json(result)
    else:
        _write_stdout(format_export_human(result) + "\n")
    return 0


def _load_viewer_input(path: str, option: str, expected_command: str) -> dict[str, Any]:
    input_path = Path(path)
    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ViewerError(
            "VISUALIZE_INPUT_INVALID",
            f"could not read {option} JSON {_display_path(input_path)}: {exc}",
        ) from None
    if not isinstance(data, dict):
        raise ViewerError(
            "VISUALIZE_INPUT_INVALID", f"{option} JSON must be an object"
        )
    if data.get("command") != expected_command:
        raise ViewerError(
            "VISUALIZE_INPUT_INVALID",
            f"{option} JSON is not a `{expected_command}` result "
            f"(command={data.get('command')!r})",
        )
    return data


def format_visualize_human(result: Mapping[str, Any]) -> str:
    lines = [
        f"Wrote offline viewer to {result.get('out_file')} "
        f"({result.get('bytes')} bytes, {result.get('runs')} runs, "
        f"{result.get('boundary_offsets')} boundary offsets)",
        "Source revisions: "
        + ("; ".join(result.get("source_revisions") or []) or "not recorded"),
        "Default comparison: A="
        + str((result.get("defaults") or {}).get("a"))
        + " vs B="
        + str((result.get("defaults") or {}).get("b")),
        "Attached artifacts: " + (", ".join(result.get("artifacts") or []) or "none"),
        "Open the file directly in a browser; it makes no network requests.",
    ]
    return "\n".join(lines)


def _run_visualize(args: argparse.Namespace) -> int:
    isolate_path = _display_path(args.isolate)
    try:
        isolate = _load_viewer_input(args.isolate, "--isolate", "isolate")
        compare = (
            _load_viewer_input(args.compare, "--compare", "compare")
            if args.compare
            else None
        )
        if args.export_dir:
            export_path = Path(args.export_dir)
            required = ("test_repro.py", "report.md", "fixture.json")
            missing = [
                name for name in required if not (export_path / name).exists()
            ]
            if not export_path.is_dir() or missing:
                raise ViewerError(
                    "VISUALIZE_EXPORT_INVALID",
                    f"--export directory {_display_path(export_path)} is missing "
                    f"required files: {missing or ['<not a directory>']}",
                )
        result = generate_viewer(
            isolate,
            args.out,
            compare=compare,
            export_dir=args.export_dir,
        )
    except ViewerError as exc:
        sys.stderr.write(f"{PROG}: {exc.code}: {exc.message}\n")
        if args.json:
            _write_json(
                error_result(
                    exc.to_dict(),
                    path=isolate_path,
                    command="visualize",
                    status="error",
                    exit_code=2,
                )
            )
        return 2
    except Exception as exc:
        error = {
            "code": "EVALUATION_ERROR",
            "message": f"viewer generation failed: {type(exc).__name__}: {exc}",
        }
        sys.stderr.write(f"{PROG}: {error['code']}: {error['message']}\n")
        if args.json:
            _write_json(
                error_result(
                    error,
                    path=isolate_path,
                    command="visualize",
                    status="error",
                    exit_code=2,
                )
            )
        return 2

    if args.json:
        _write_json(result)
    else:
        _write_stdout(format_visualize_human(result) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        return _run_inspect(args)
    if args.command == "replay":
        return _run_replay(args)
    if args.command == "compare":
        return _run_compare(args)
    if args.command == "isolate":
        return _run_isolate(args)
    if args.command == "export":
        return _run_export(args)
    if args.command == "visualize":
        return _run_visualize(args)
    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
