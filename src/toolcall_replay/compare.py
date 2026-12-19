"""Evaluate assembled or recorded tool-call fragments and report findings.

Every result carries its evidence label: ``recorded`` (fragments read from a
trace file), ``synthetic`` (hand-written fixtures), or ``replayed`` (events
emitted by a parser worker). The evaluator never executes a tool.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

from jsonschema import Draft202012Validator, SchemaError

from .assemble import AssembledCall, assemble
from .trace import DeltaEvent, Trace, evidence_for_trace

PASS = "pass"
FAIL = "fail"
SKIPPED = "skipped"
INCOMPLETE = "incomplete"
INVALID = "invalid"
ERROR = "error"

RESULT_SCHEMA_VERSION = 1
TOOL_NAME = "toolcall-replay"

_NO_EVIDENCE_DETAIL = (
    "insufficient evidence: the trace has no observed fragments and no replay "
    "events were supplied; inputs and expectations alone cannot show what a "
    "parser emitted"
)


def _check(status: str, detail: str = "") -> dict[str, str]:
    return {"status": status, "detail": detail}


def json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def json_path(parts: Iterable[Any]) -> str:
    path = "$"
    for part in parts:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            path += f".{part}"
    return path


def _empty_json_info(reason: str | None = "incomplete") -> dict[str, Any]:
    return {
        "valid": None,
        "parsed": None,
        "value": None,
        "error": None,
        "reason": reason,
        "position": None,
        "line": None,
        "column": None,
        "hint": None,
    }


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


def check_json(arguments: str | None) -> dict[str, Any]:
    """Decode a complete arguments string; report JSON syntax and object shape."""

    info = _empty_json_info(None)
    if arguments is None:
        info.update(
            {
                "valid": False,
                "parsed": False,
                "error": "no arguments fragment was emitted",
                "reason": "absent",
            }
        )
        return info
    if arguments == "":
        info.update(
            {
                "valid": False,
                "parsed": False,
                "error": "arguments fragment is empty",
                "reason": "empty",
            }
        )
        return info
    try:
        value = json.loads(arguments, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        info.update(
            {
                "valid": False,
                "parsed": False,
                "error": exc.msg,
                "reason": "syntax",
                "position": exc.pos,
                "line": exc.lineno,
                "column": exc.colno,
            }
        )
        if exc.pos >= len(arguments):
            info["hint"] = (
                "unexpected end of JSON input (possibly a missing closing brace "
                "or bracket)"
            )
        return info
    except RecursionError:
        info.update(
            {
                "valid": False,
                "parsed": False,
                "error": "JSON is nested too deeply to decode",
                "reason": "syntax",
            }
        )
        return info
    except ValueError as exc:
        info.update(
            {
                "valid": False,
                "parsed": False,
                "error": str(exc),
                "reason": "syntax",
            }
        )
        return info
    if _contains_non_finite(value):
        info.update(
            {
                "valid": False,
                "parsed": False,
                "error": "JSON number is out of range (non-finite)",
                "reason": "syntax",
            }
        )
        return info
    if not isinstance(value, dict):
        info.update(
            {
                "valid": False,
                "parsed": True,
                "value": value,
                "error": (
                    "arguments must be a JSON object, got " + json_type(value)
                ),
                "reason": "not_object",
            }
        )
        return info
    info.update({"valid": True, "parsed": True, "value": value})
    return info


def diff_values(expected: Any, actual: Any, path: str = "$") -> list[dict[str, Any]]:
    """Strict, type-preserving deep comparison (1, 1.0 and True all differ)."""

    expected_type = json_type(expected)
    actual_type = json_type(actual)
    if expected_type != actual_type:
        return [
            {
                "path": path,
                "kind": "type",
                "expected": expected,
                "expected_type": expected_type,
                "actual": actual,
                "actual_type": actual_type,
            }
        ]
    if isinstance(expected, dict):
        diffs: list[dict[str, Any]] = []
        for key, expected_value in expected.items():
            child = f"{path}.{key}"
            if key not in actual:
                diffs.append(
                    {
                        "path": child,
                        "kind": "missing",
                        "expected": expected_value,
                        "expected_type": json_type(expected_value),
                        "actual": None,
                        "actual_type": "absent",
                    }
                )
            else:
                diffs.extend(diff_values(expected_value, actual[key], child))
        for key, actual_value in actual.items():
            if key not in expected:
                diffs.append(
                    {
                        "path": f"{path}.{key}",
                        "kind": "unexpected",
                        "expected": None,
                        "expected_type": "absent",
                        "actual": actual_value,
                        "actual_type": json_type(actual_value),
                    }
                )
        return diffs
    if isinstance(expected, list):
        diffs = []
        if len(expected) != len(actual):
            diffs.append(
                {
                    "path": path,
                    "kind": "length",
                    "expected": len(expected),
                    "expected_type": "integer",
                    "actual": len(actual),
                    "actual_type": "integer",
                }
            )
        for i, (expected_item, actual_item) in enumerate(zip(expected, actual)):
            diffs.extend(diff_values(expected_item, actual_item, f"{path}[{i}]"))
        return diffs
    if expected != actual:
        return [
            {
                "path": path,
                "kind": "value",
                "expected": expected,
                "expected_type": expected_type,
                "actual": actual,
                "actual_type": actual_type,
            }
        ]
    return []


def _find_tool_schema(trace: Trace, name: str | None) -> tuple[bool, dict[str, Any]]:
    if name is None:
        return False, {}
    for tool in trace.request.tools:
        if tool.function.name == name:
            return True, tool.function.parameters or {}
    return False, {}


def _validate_against_schema(
    value: Any, schema: dict[str, Any], name: str
) -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        errors = [
            {
                "path": json_path(err.absolute_path),
                "message": err.message,
                "validator": err.validator,
            }
            for err in validator.iter_errors(value)
        ]
    except SchemaError as exc:
        return None, f"invalid schema for tool {name!r}: {exc.message}"
    except Exception as exc:
        return None, (
            f"invalid schema for tool {name!r}: {type(exc).__name__}: {exc}"
        )
    errors.sort(key=lambda item: (item["path"], item["message"]))
    return errors, None


def _finding(
    code: str,
    message: str,
    *,
    index: int | None = None,
    step: int | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": "error",
        "index": index,
        "step": step,
        "message": message,
        "details": details or {},
    }


def trace_meta(trace: Trace, path: str | None, *, complete: bool) -> dict[str, Any]:
    return {
        "path": path,
        "kind": trace.kind,
        "source": trace.source,
        "engine": trace.engine.model_dump(mode="json", exclude_none=True),
        "steps": len(trace.chunks),
        "complete": complete,
    }


def _aggregate(statuses: list[str]) -> str | None:
    if FAIL in statuses:
        return FAIL
    if PASS in statuses:
        return PASS
    return None


def _result(
    trace: Trace,
    *,
    path: str | None,
    command: str,
    evidence: str,
    status: str,
    exit_code: int,
    checks: dict[str, dict[str, str]],
    calls: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    error: dict[str, Any] | None,
    complete: bool,
) -> dict[str, Any]:
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "command": command,
        "trace": trace_meta(trace, path, complete=complete),
        "evidence": evidence,
        "status": status,
        "exit_code": exit_code,
        "checks": checks,
        "calls": calls,
        "findings": findings,
        "error": error,
    }


def _call_shell(call: AssembledCall, expected: Any | None) -> dict[str, Any]:
    return {
        "index": call.index,
        "name": call.name,
        "arguments": call.arguments,
        "name_fragments": [
            {"step": fragment.step, "text": fragment.text}
            for fragment in call.name_fragments
        ],
        "argument_fragments": [
            {"step": fragment.step, "text": fragment.text}
            for fragment in call.argument_fragments
        ],
        "expected": expected.as_dict() if expected is not None else None,
    }


def _missing_evidence_result(
    trace: Trace, *, path: str | None, command: str, evidence: str | None
) -> dict[str, Any]:
    checks = {
        "completion": _check(
            PASS if trace.is_complete else FAIL,
            (
                f"{len(trace.chunks)} steps; final chunk is complete"
                if trace.is_complete
                else "final chunk is not marked finished"
            ),
        ),
        "tool_count": _check(SKIPPED, "no observed fragments to evaluate"),
        "names": _check(SKIPPED, "no observed fragments to evaluate"),
        "json": _check(SKIPPED, "no observed fragments to evaluate"),
        "schema": _check(SKIPPED, "no observed fragments to evaluate"),
        "expected_values": _check(SKIPPED, "no observed fragments to evaluate"),
    }
    return _result(
        trace,
        path=path,
        command=command,
        evidence="none",
        status=INCOMPLETE,
        exit_code=2,
        checks=checks,
        calls=[],
        findings=[],
        error={
            "code": "MISSING_OBSERVED_FRAGMENTS",
            "message": _NO_EVIDENCE_DETAIL,
        },
        complete=trace.is_complete,
    )


def _incomplete_result(
    trace: Trace,
    calls: list[AssembledCall],
    *,
    path: str | None,
    command: str,
    evidence: str,
    reason: str,
    reason_code: str,
    replay: bool,
    finish_status: str | None,
) -> dict[str, Any]:
    call_reason = "incomplete capture"
    expected_by_index = (
        {event.index: event for event in trace.expected}
        if trace.expected is not None
        else {}
    )
    calls_out: list[dict[str, Any]] = []
    for call in calls:
        expected = expected_by_index.get(call.index)
        shell = _call_shell(call, expected)
        tool_name = call.name
        shell["checks"] = {
            "name": SKIPPED,
            "json": SKIPPED,
            "schema": SKIPPED,
            "expected_values": SKIPPED,
        }
        shell["json"] = _empty_json_info("incomplete")
        shell["schema"] = {
            "status": SKIPPED,
            "tool": tool_name,
            "errors": [],
            "reason": call_reason,
        }
        shell["expected_values"] = {
            "status": SKIPPED,
            "diffs": [],
            "reason": call_reason,
        }
        calls_out.append(shell)
    checks = {
        "completion": _check(FAIL, f"{len(trace.chunks)} steps; {reason}"),
        "tool_count": _check(SKIPPED, call_reason),
        "names": _check(SKIPPED, call_reason),
        "json": _check(SKIPPED, call_reason),
        "schema": _check(SKIPPED, call_reason),
        "expected_values": _check(SKIPPED, call_reason),
    }
    details: dict[str, Any] = {
        "reason": reason_code,
        "steps": len(trace.chunks),
    }
    if replay:
        details["finish_status"] = finish_status
    return _result(
        trace,
        path=path,
        command=command,
        evidence=evidence,
        status=INCOMPLETE,
        exit_code=2,
        checks=checks,
        calls=calls_out,
        findings=[],
        error={
            "code": "INCOMPLETE_TRACE",
            "message": f"capture is incomplete: {reason}",
            "details": details,
        },
        complete=False,
    )


def inspect_trace(
    trace: Trace,
    *,
    calls: list[AssembledCall] | None = None,
    events: Iterable[DeltaEvent | Mapping[str, Any]] | None = None,
    evidence: str | None = None,
    path: str | None = None,
    command: str = "inspect",
    finish_status: str | None = None,
) -> dict[str, Any]:
    """Evaluate fragments from a trace, a list of calls, or replayed events.

    With no ``calls``/``events``, the recorded ``observed`` fragments are read
    from disk and labeled ``recorded`` (or ``synthetic`` for synthetic traces);
    completion comes from the trace's finish event and ``finish_status`` is
    ignored. When replayed ``events`` or ``calls`` are supplied, the result is
    labeled ``replayed`` and completion requires both a finished trace and a
    replay ``finish_status`` of ``"completed"``.
    """

    from_observed = calls is None and events is None
    if from_observed:
        if trace.observed is None:
            return _missing_evidence_result(
                trace, path=path, command=command, evidence=evidence
            )
        calls = assemble(trace.observed)
        evidence_label = evidence or evidence_for_trace(trace)
        complete = trace.is_complete
        reason_code = "missing_finish_event"
        reason = "the final chunk is not marked finished (missing finish event)"
    else:
        if calls is None:
            calls = assemble(events if events is not None else [])
        evidence_label = evidence or "replayed"
        if not trace.is_complete:
            complete = False
            reason_code = "missing_finish_event"
            reason = "the final chunk is not marked finished (missing finish event)"
        elif finish_status is None:
            complete = False
            reason_code = "finish_status_missing"
            reason = "the replay did not report a finish_status"
        elif finish_status != "completed":
            complete = False
            reason_code = "finish_status_not_completed"
            reason = (
                f"the replay reported finish_status {finish_status!r}, "
                "not 'completed'"
            )
        else:
            complete = True
            reason_code = ""
            reason = ""

    if not complete:
        return _incomplete_result(
            trace,
            calls,
            path=path,
            command=command,
            evidence=evidence_label,
            reason=reason,
            reason_code=reason_code,
            replay=not from_observed,
            finish_status=finish_status,
        )

    findings: list[dict[str, Any]] = []
    expected_by_index = (
        {event.index: event for event in trace.expected}
        if trace.expected is not None
        else {}
    )
    calls_by_index = {call.index: call for call in calls}

    checks: dict[str, dict[str, str]] = {}
    completion_detail = f"{len(trace.chunks)} steps; final chunk is marked finished"
    if not from_observed:
        completion_detail += "; replay finish_status='completed'"
    checks["completion"] = _check(PASS, completion_detail)

    if trace.expected is None:
        checks["tool_count"] = _check(
            SKIPPED, "trace supplies no expected calls"
        )
        missing_indexes: list[int] = []
        extra_indexes: list[int] = []
    else:
        missing_indexes = [
            i for i in range(len(trace.expected)) if i not in calls_by_index
        ]
        extra_indexes = [
            call.index for call in calls if call.index >= len(trace.expected)
        ]
        for i in missing_indexes:
            expected = trace.expected[i]
            findings.append(
                _finding(
                    "MISSING_CALL",
                    f"expected call {i} ({expected.name!r}) was not emitted",
                    index=i,
                    details={"expected": expected.as_dict()},
                )
            )
        for i in extra_indexes:
            call = calls_by_index[i]
            findings.append(
                _finding(
                    "UNEXPECTED_CALL",
                    f"call {i} was emitted but the trace expects only "
                    f"{len(trace.expected)} call(s)",
                    index=i,
                    details={
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                )
            )
        if missing_indexes or extra_indexes:
            expected_detail = (
                f"expected {len(trace.expected)} call(s) at indexes "
                f"0..{len(trace.expected) - 1}"
                if trace.expected
                else "expected no calls"
            )
            checks["tool_count"] = _check(
                FAIL,
                f"{expected_detail}; emitted indexes "
                f"{[call.index for call in calls]}",
            )
        else:
            checks["tool_count"] = _check(
                PASS,
                f"{len(trace.expected)} call(s) emitted in index order",
            )

    calls_out: list[dict[str, Any]] = []
    name_statuses: list[str] = []
    json_statuses: list[str] = []
    schema_statuses: list[str] = []
    expected_value_statuses: list[str] = []

    for call in calls:
        expected = expected_by_index.get(call.index)
        shell = _call_shell(call, expected)
        call_checks = {
            "name": SKIPPED,
            "json": SKIPPED,
            "schema": SKIPPED,
            "expected_values": SKIPPED,
        }

        if expected is not None:
            if call.name == expected.name:
                call_checks["name"] = PASS
            else:
                call_checks["name"] = FAIL
                actual = (
                    "no name fragment was emitted"
                    if call.name is None
                    else f"emitted name {call.name!r}"
                )
                findings.append(
                    _finding(
                        "NAME_MISMATCH",
                        f"call {call.index}: expected name {expected.name!r}, "
                        f"{actual}",
                        index=call.index,
                        step=call.last_name_step,
                        details={"expected": expected.name, "actual": call.name},
                    )
                )
            name_statuses.append(call_checks["name"])

        json_info = check_json(call.arguments)
        if json_info["valid"]:
            call_checks["json"] = PASS
        else:
            call_checks["json"] = FAIL
            reason = json_info["reason"]
            if reason == "syntax":
                message = (
                    f"call {call.index}: arguments are not valid JSON: "
                    f"{json_info['error']}"
                )
            elif reason == "not_object":
                message = f"call {call.index}: {json_info['error']}"
            else:
                message = f"call {call.index}: {json_info['error']}"
            details: dict[str, Any] = {
                "arguments": call.arguments,
                "reason": reason,
                "error": json_info["error"],
            }
            for key in ("position", "line", "column", "hint"):
                if json_info.get(key) is not None:
                    details[key] = json_info[key]
            findings.append(
                _finding(
                    "INVALID_ARGUMENT_JSON",
                    message,
                    index=call.index,
                    step=call.last_argument_step,
                    details=details,
                )
            )
        json_statuses.append(call_checks["json"])

        schema_tool_name = call.name
        schema_info: dict[str, Any] = {
            "status": SKIPPED,
            "tool": schema_tool_name,
            "errors": [],
            "reason": None,
        }
        if not json_info["valid"]:
            schema_info["reason"] = "arguments are not a valid JSON object"
        elif not schema_tool_name:
            schema_info["reason"] = (
                "call emitted no usable tool name; schema not selected"
            )
        else:
            found, schema = _find_tool_schema(trace, schema_tool_name)
            if not found:
                call_checks["schema"] = FAIL
                schema_info.update(
                    {
                        "status": FAIL,
                        "reason": (
                            f"tool {schema_tool_name!r} is not declared in "
                            "request.tools"
                        ),
                    }
                )
                findings.append(
                    _finding(
                        "UNKNOWN_TOOL",
                        f"call {call.index}: tool {schema_tool_name!r} is not "
                        "declared in request.tools",
                        index=call.index,
                        step=call.last_argument_step,
                        details={"tool": schema_tool_name},
                    )
                )
            else:
                errors, schema_error = _validate_against_schema(
                    json_info["value"], schema, schema_tool_name
                )
                if schema_error is not None:
                    call_checks["schema"] = FAIL
                    schema_info.update({"status": FAIL, "reason": schema_error})
                    findings.append(
                        _finding(
                            "INVALID_TOOL_SCHEMA",
                            f"call {call.index}: {schema_error}",
                            index=call.index,
                            step=call.last_argument_step,
                            details={"tool": schema_tool_name},
                        )
                    )
                elif errors:
                    call_checks["schema"] = FAIL
                    schema_info.update({"status": FAIL, "errors": errors})
                    summary = "; ".join(
                        f"{error['path']}: {error['message']}" for error in errors
                    )
                    findings.append(
                        _finding(
                            "SCHEMA_MISMATCH",
                            f"call {call.index}: arguments do not match the "
                            f"schema for {schema_tool_name!r}: {summary}",
                            index=call.index,
                            step=call.last_argument_step,
                            details={
                                "tool": schema_tool_name,
                                "errors": errors,
                            },
                        )
                    )
                else:
                    call_checks["schema"] = PASS
                    schema_info["status"] = PASS
        schema_statuses.append(call_checks["schema"])

        expected_values_info: dict[str, Any] = {
            "status": SKIPPED,
            "diffs": [],
            "reason": None,
        }
        if expected is None:
            expected_values_info["reason"] = "no expected call for this index"
        elif "arguments" not in expected.model_fields_set:
            expected_values_info["reason"] = "expected call supplies no arguments"
        elif not json_info["valid"]:
            expected_values_info["reason"] = "arguments are not a valid JSON object"
        else:
            diffs = diff_values(expected.arguments, json_info["value"])
            if not diffs:
                call_checks["expected_values"] = PASS
                expected_values_info["status"] = PASS
            else:
                call_checks["expected_values"] = FAIL
                expected_values_info["status"] = FAIL
                expected_values_info["diffs"] = diffs
                summary = "; ".join(
                    f"{diff['path']}: expected "
                    f"{json.dumps(diff['expected'], ensure_ascii=False)} "
                    f"({diff['expected_type']}), got "
                    f"{json.dumps(diff['actual'], ensure_ascii=False)} "
                    f"({diff['actual_type']})"
                    for diff in diffs
                )
                findings.append(
                    _finding(
                        "EXPECTED_VALUE_MISMATCH",
                        f"call {call.index}: decoded arguments do not match "
                        f"expected values: {summary}",
                        index=call.index,
                        step=call.last_argument_step,
                        details={
                            "expected": expected.arguments,
                            "actual": json_info["value"],
                            "diffs": diffs,
                        },
                    )
                )
            expected_value_statuses.append(call_checks["expected_values"])

        shell["checks"] = call_checks
        shell["json"] = json_info
        shell["schema"] = schema_info
        shell["expected_values"] = expected_values_info
        calls_out.append(shell)

    if trace.expected is None:
        checks["names"] = _check(SKIPPED, "trace supplies no expected calls")
    else:
        status = _aggregate(name_statuses)
        if status == FAIL:
            checks["names"] = _check(FAIL, "one or more call names differ")
        elif missing_indexes:
            checks["names"] = _check(
                SKIPPED,
                f"{len(missing_indexes)} expected call(s) missing; emitted "
                "names checked where present",
            )
        elif len(trace.expected) == 0 and not calls:
            checks["names"] = _check(PASS, "no calls expected or emitted")
        elif len(trace.expected) == 0:
            checks["names"] = _check(
                SKIPPED, "trace expects no calls; emitted calls are unexpected"
            )
        elif status == PASS:
            checks["names"] = _check(PASS, "emitted call names match expectations")
        else:
            checks["names"] = _check(SKIPPED, "no emitted call names to compare")

    json_status = _aggregate(json_statuses)
    if json_status is None:
        if trace.expected is not None and len(trace.expected) == 0 and not calls:
            checks["json"] = _check(PASS, "no calls to validate")
        elif not calls:
            checks["json"] = _check(SKIPPED, "no calls were emitted")
        else:
            checks["json"] = _check(SKIPPED, "arguments were not evaluated")
    elif json_status == FAIL:
        checks["json"] = _check(FAIL, "one or more argument strings are not valid JSON objects")
    else:
        checks["json"] = _check(PASS, "all assembled arguments are valid JSON objects")

    schema_status = _aggregate(schema_statuses)
    if schema_status is None:
        if trace.expected is not None and len(trace.expected) == 0 and not calls:
            checks["schema"] = _check(PASS, "no calls to validate")
        elif not calls:
            checks["schema"] = _check(SKIPPED, "no calls were emitted")
        else:
            checks["schema"] = _check(SKIPPED, "schema check was not evaluated")
    elif schema_status == FAIL:
        checks["schema"] = _check(FAIL, "one or more calls failed schema validation")
    else:
        checks["schema"] = _check(PASS, "all calls match their tool schemas")

    if trace.expected is None:
        checks["expected_values"] = _check(
            SKIPPED, "trace supplies no expected calls"
        )
    else:
        status = _aggregate(expected_value_statuses)
        if status == FAIL:
            checks["expected_values"] = _check(
                FAIL, "one or more decoded argument values differ from expectations"
            )
        elif missing_indexes:
            checks["expected_values"] = _check(
                SKIPPED,
                f"{len(missing_indexes)} expected call(s) missing; expected "
                "values not fully checked",
            )
        elif status is None:
            if len(trace.expected) == 0 and not calls:
                checks["expected_values"] = _check(
                    PASS, "no calls expected or emitted"
                )
            else:
                checks["expected_values"] = _check(
                    SKIPPED, "expected values were not evaluated"
                )
        else:
            checks["expected_values"] = _check(
                PASS, "all decoded arguments match expected values"
            )

    status = FAIL if findings else PASS
    return _result(
        trace,
        path=path,
        command=command,
        evidence=evidence_label,
        status=status,
        exit_code=1 if findings else 0,
        checks=checks,
        calls=calls_out,
        findings=findings,
        error=None,
        complete=True,
    )


def error_result(
    error: Any,
    *,
    path: str | None,
    command: str = "inspect",
    status: str = INVALID,
    exit_code: int = 2,
    evidence: str = "none",
    trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a result envelope for a trace that could not be evaluated."""

    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "command": command,
        "trace": trace if trace is not None else {"path": path},
        "evidence": evidence,
        "status": status,
        "exit_code": exit_code,
        "checks": {},
        "calls": [],
        "findings": [],
        "error": error,
    }
