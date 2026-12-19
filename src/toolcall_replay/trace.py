"""Versioned trace contract for toolcall-replay.

A trace file is plain JSON. Version 1 describes one completion choice with
one-based parser steps and zero-based tool call indexes. Text and fragments
are preserved exactly; token IDs are integers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SCHEMA_VERSION = 1

StrictStep = Annotated[int, Field(strict=True, ge=1)]
StrictIndex = Annotated[int, Field(strict=True, ge=0)]
StrictTokenId = Annotated[int, Field(strict=True, ge=0)]
StrictBool = Annotated[bool, Field(strict=True)]


class TraceError(Exception):
    """A trace could not be loaded or does not satisfy the v1 contract."""

    def __init__(
        self, code: str, message: str, details: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            out["details"] = self.details
        return out


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EngineInfo(_StrictModel):
    name: str = Field(min_length=1)
    reported_version: str | None = None
    parser: str = Field(min_length=1)


class TokenizerInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: str = Field(min_length=1)
    vocab: dict[str, StrictTokenId] = Field(default_factory=dict)


class FunctionDef(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = Field(min_length=1)
    description: str | None = None
    parameters: dict[str, Any] | None = None


class ToolDef(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["function"] = "function"
    function: FunctionDef


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[Any] = Field(default_factory=list)
    tools: list[ToolDef] = Field(default_factory=list)
    tool_choice: Any = "auto"


class Chunk(_StrictModel):
    text: str
    ids: list[StrictTokenId]
    finished: StrictBool = False


class DeltaEvent(_StrictModel):
    step: StrictStep
    index: StrictIndex
    id: str | None = None
    type: str | None = None
    name: str | None = None
    arguments: str | None = None


class ExpectedCall(_StrictModel):
    index: StrictIndex
    name: str
    arguments: Any = None

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"index": self.index, "name": self.name}
        if "arguments" in self.model_fields_set:
            data["arguments"] = self.arguments
        return data


class Trace(_StrictModel):
    schema_version: Literal[1]
    source: str | None = None
    kind: Literal["parser_fixture", "recorded", "synthetic"]
    engine: EngineInfo
    tokenizer: TokenizerInfo
    request: ChatRequest
    chunks: list[Chunk]
    observed: list[DeltaEvent] | None = None
    expected: list[ExpectedCall] | None = None
    capture: dict[str, Any] | None = None

    @property
    def is_complete(self) -> bool:
        return bool(self.chunks) and bool(self.chunks[-1].finished)

    @model_validator(mode="after")
    def _check_invariants(self) -> "Trace":
        step_count = len(self.chunks)
        for i, chunk in enumerate(self.chunks[:-1]):
            if chunk.finished:
                raise ValueError(
                    f"chunks[{i}].finished is true before the final chunk; "
                    "the finish event must be the last chunk"
                )

        if self.observed is not None:
            seen: set[int] = set()
            previous_step = 0
            for i, event in enumerate(self.observed):
                if event.step > step_count:
                    raise ValueError(
                        f"observed[{i}].step {event.step} is outside 1..{step_count} "
                        "(the number of chunks)"
                    )
                if event.step < previous_step:
                    raise ValueError(
                        f"observed[{i}].step {event.step} is out of order; observed "
                        "events must be ordered by non-decreasing step"
                    )
                previous_step = event.step
                seen.add(event.index)
            if seen and seen != set(range(max(seen) + 1)):
                raise ValueError(
                    "observed call indexes must be contiguous starting at 0; "
                    f"got {sorted(seen)}"
                )

        if self.expected is not None:
            indexes = [event.index for event in self.expected]
            if indexes != list(range(len(self.expected))):
                raise ValueError(
                    "expected call indexes must be 0.."
                    f"{len(self.expected) - 1} in order; got {indexes}"
                )

        return self


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _finite_json_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"number is out of range for JSON: {text}")
    return value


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


def _validation_error_message(exc: ValidationError) -> tuple[str, dict[str, Any]]:
    errors: list[dict[str, str]] = []
    for err in exc.errors():
        msg = str(err.get("msg", ""))
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, ") :]
        loc = ".".join(str(part) for part in err.get("loc", ()))
        errors.append(
            {
                "field": loc or "<root>",
                "message": msg,
                "type": str(err.get("type", "")),
            }
        )
    first = errors[0]
    if first["field"] == "<root>":
        message = f"invalid trace: {first['message']}"
    else:
        message = f"invalid trace: {first['field']}: {first['message']}"
    if len(errors) > 1:
        message += f" (and {len(errors) - 1} more validation error(s))"
    return message, {"errors": errors}


def trace_from_dict(data: Any) -> Trace:
    """Validate a decoded JSON value against the v1 trace contract."""

    if not isinstance(data, dict):
        raise TraceError(
            "INVALID_TRACE",
            f"trace must be a JSON object, got {type(data).__name__}",
        )
    if "schema_version" not in data:
        raise TraceError(
            "INVALID_TRACE",
            "trace is missing required field 'schema_version'",
            {"field": "schema_version"},
        )
    version = data["schema_version"]
    if type(version) is not int:
        raise TraceError(
            "INVALID_TRACE",
            f"schema_version must be the integer {SCHEMA_VERSION}, "
            f"got {type(version).__name__} {version!r}",
            {"field": "schema_version"},
        )
    if version != SCHEMA_VERSION:
        raise TraceError(
            "UNSUPPORTED_SCHEMA_VERSION",
            f"unsupported schema_version {version!r}; this build supports "
            f"schema_version {SCHEMA_VERSION}",
            {"supported": [SCHEMA_VERSION], "got": version},
        )
    if _contains_non_finite(data):
        raise TraceError(
            "INVALID_TRACE",
            "trace contains a non-finite number",
            {"field": "<root>"},
        )
    try:
        return Trace.model_validate(data)
    except ValidationError as exc:
        message, details = _validation_error_message(exc)
        raise TraceError("INVALID_TRACE", message, details) from None


def load_trace(path: str | Path) -> Trace:
    """Read and validate a trace JSON file without touching any parser."""

    trace_path = Path(path)
    try:
        raw = trace_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise TraceError(
            "TRACE_NOT_FOUND", f"trace file not found: {trace_path}"
        ) from None
    except IsADirectoryError:
        raise TraceError(
            "TRACE_NOT_READABLE", f"trace path is a directory: {trace_path}"
        ) from None
    except UnicodeDecodeError as exc:
        raise TraceError(
            "INVALID_TRACE_JSON",
            f"trace file is not valid UTF-8: {exc.reason}",
        ) from None
    except OSError as exc:
        raise TraceError(
            "TRACE_NOT_READABLE",
            f"could not read trace file {trace_path}: {exc.strerror or exc}",
        ) from None

    try:
        data = json.loads(
            raw,
            parse_constant=_reject_json_constant,
            parse_float=_finite_json_float,
        )
    except json.JSONDecodeError as exc:
        raise TraceError(
            "INVALID_TRACE_JSON",
            f"trace file is not valid JSON: {exc.msg} "
            f"(line {exc.lineno}, column {exc.colno})",
            {"line": exc.lineno, "column": exc.colno, "position": exc.pos},
        ) from None
    except RecursionError:
        raise TraceError(
            "INVALID_TRACE_JSON",
            "trace file is nested too deeply to decode",
        ) from None
    except ValueError as exc:
        raise TraceError(
            "INVALID_TRACE_JSON",
            f"trace file is not valid JSON: {exc}",
        ) from None
    return trace_from_dict(data)


def evidence_for_trace(trace: Trace) -> str:
    """Where the recorded fragments in a trace came from."""

    if trace.observed is None:
        return "none"
    if trace.kind == "synthetic":
        return "synthetic"
    return "recorded"
