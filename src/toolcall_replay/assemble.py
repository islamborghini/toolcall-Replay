"""Assemble ordered parser deltas into complete tool calls by call index."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .trace import DeltaEvent


@dataclass(frozen=True)
class Fragment:
    step: int
    text: str


@dataclass
class AssembledCall:
    index: int
    name: str | None = None
    arguments: str | None = None
    name_fragments: list[Fragment] = field(default_factory=list)
    argument_fragments: list[Fragment] = field(default_factory=list)

    @property
    def last_name_step(self) -> int | None:
        return self.name_fragments[-1].step if self.name_fragments else None

    @property
    def last_argument_step(self) -> int | None:
        return self.argument_fragments[-1].step if self.argument_fragments else None


def _event_fields(
    event: DeltaEvent | Mapping[str, Any],
) -> tuple[int, int, str | None, str | None]:
    if isinstance(event, DeltaEvent):
        return event.step, event.index, event.name, event.arguments
    if isinstance(event, Mapping):
        if "step" not in event or "index" not in event:
            raise ValueError("delta event is missing 'step' or 'index'")
        step = event["step"]
        index = event["index"]
        name = event.get("name")
        arguments = event.get("arguments")
        if type(step) is not int or step < 1:
            raise ValueError(
                f"delta event step must be a positive integer, got {step!r}"
            )
        if type(index) is not int or index < 0:
            raise ValueError(
                f"delta event index must be a non-negative integer, got {index!r}"
            )
        if name is not None and not isinstance(name, str):
            raise ValueError("delta event name must be a string or null")
        if arguments is not None and not isinstance(arguments, str):
            raise ValueError("delta event arguments must be a string or null")
        return step, index, name, arguments
    raise TypeError(f"unsupported delta event type: {type(event).__name__}")


def assemble(events: Iterable[DeltaEvent | Mapping[str, Any]]) -> list[AssembledCall]:
    """Combine deltas by call index, preserving order within each step.

    Name and argument fragments are appended only when the field is present
    (not None). An empty string is a present fragment and is retained with its
    step; an absent fragment leaves the accumulated value as None.
    """

    calls: dict[int, AssembledCall] = {}
    for event in events:
        step, index, name, arguments = _event_fields(event)
        call = calls.get(index)
        if call is None:
            call = AssembledCall(index=index)
            calls[index] = call
        if name is not None:
            call.name = (call.name or "") + name
            call.name_fragments.append(Fragment(step=step, text=name))
        if arguments is not None:
            call.arguments = (call.arguments or "") + arguments
            call.argument_fragments.append(Fragment(step=step, text=arguments))
    return [calls[index] for index in sorted(calls)]
