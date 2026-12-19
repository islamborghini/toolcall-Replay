"""Command-line interface for toolcall-replay."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping
from typing import Any, Sequence

from . import __version__
from .compare import (
    RESULT_SCHEMA_VERSION,
    TOOL_NAME,
    error_result,
    inspect_trace,
    trace_meta,
)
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        return _run_inspect(args)
    if args.command == "replay":
        return _run_replay(args)
    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
