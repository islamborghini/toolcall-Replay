from __future__ import annotations

import pytest

from support import INTERLEAVED, READ_PDF
from toolcall_replay.assemble import Fragment, assemble
from toolcall_replay.trace import load_trace


def test_recorded_observation_assembles_to_malformed_arguments() -> None:
    trace = load_trace(READ_PDF)

    calls = assemble(trace.observed)

    assert len(calls) == 1
    call = calls[0]
    assert call.index == 0
    assert call.name == "read_pdf"
    assert call.arguments == '{"page": 1'
    assert call.name_fragments == [Fragment(step=2, text="read_pdf")]
    assert call.argument_fragments == [
        Fragment(step=2, text=""),
        Fragment(step=3, text="{"),
        Fragment(step=4, text='"page": 1'),
    ]


def test_split_names_are_concatenated_in_step_order() -> None:
    calls = assemble(
        [
            {"step": 1, "index": 0, "name": "read_"},
            {"step": 2, "index": 0, "name": "pdf", "arguments": '{"page"'},
            {"step": 2, "index": 0, "arguments": ": 1}"},
        ]
    )

    assert calls[0].name == "read_pdf"
    assert calls[0].arguments == '{"page": 1}'
    assert calls[0].name_fragments == [
        Fragment(step=1, text="read_"),
        Fragment(step=2, text="pdf"),
    ]
    assert calls[0].argument_fragments == [
        Fragment(step=2, text='{"page"'),
        Fragment(step=2, text=": 1}"),
    ]


def test_absent_empty_and_empty_object_are_distinct() -> None:
    calls = assemble(
        [
            {"step": 1, "index": 0, "name": "noop"},
            {"step": 1, "index": 1, "name": "noop", "arguments": ""},
            {"step": 1, "index": 2, "name": "noop", "arguments": "{}"},
            {"step": 2, "index": 3, "name": "noop"},
            {"step": 2, "index": 3},
        ]
    )

    assert calls[0].arguments is None
    assert calls[0].argument_fragments == []

    assert calls[1].arguments == ""
    assert calls[1].argument_fragments == [Fragment(step=1, text="")]

    assert calls[2].arguments == "{}"
    assert calls[2].argument_fragments == [Fragment(step=1, text="{}")]

    assert calls[3].arguments is None
    assert calls[3].name == "noop"
    assert [f.step for f in calls[3].name_fragments] == [2]


def test_event_with_no_fragments_creates_an_empty_call() -> None:
    calls = assemble([{"step": 3, "index": 0}])

    assert len(calls) == 1
    assert calls[0].name is None
    assert calls[0].arguments is None
    assert calls[0].name_fragments == []
    assert calls[0].argument_fragments == []


def test_interleaved_calls_are_grouped_by_index_with_order_preserved() -> None:
    trace = load_trace(INTERLEAVED)
    calls = assemble(trace.observed)

    assert [c.index for c in calls] == [0, 1]
    assert calls[0].name == "read_pdf"
    assert calls[1].name == "search"
    assert calls[0].arguments == '{"page": 2, "note": "café ☕ \\"quoted\\""}'
    assert calls[1].arguments == '{"query": "naïve \\"tools\\"", "limit": 3}'

    assert [(f.step, f.text) for f in calls[0].argument_fragments] == [
        (2, '{"page": 2, "note": "café ☕ \\"quo'),
        (4, 'ted\\""}'),
        (5, ""),
    ]
    assert [(f.step, f.text) for f in calls[1].argument_fragments] == [
        (3, '{"query": "naïve \\"tools\\"", "limit": 3}'),
        (5, ""),
    ]
    assert [(f.step, f.text) for f in calls[0].name_fragments] == [
        (1, "read_"),
        (2, "pdf"),
    ]
    assert [(f.step, f.text) for f in calls[1].name_fragments] == [
        (1, "sea"),
        (2, "rch"),
    ]


def test_name_and_arguments_in_the_same_event_both_register_at_that_step() -> None:
    calls = assemble(
        [
            {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""},
            {"step": 4, "index": 1, "name": "search", "arguments": '{"query": "x"}'},
        ]
    )

    assert calls[0].name_fragments == [Fragment(step=2, text="read_pdf")]
    assert calls[1].name_fragments == [Fragment(step=4, text="search")]
    assert calls[1].argument_fragments == [Fragment(step=4, text='{"query": "x"}')]


def test_empty_terminal_deltas_do_not_change_the_assembled_call() -> None:
    calls = assemble(
        [
            {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""},
            {"step": 3, "index": 0, "arguments": "{"},
            {"step": 4, "index": 0, "arguments": '"page": 1}'},
            {"step": 5, "index": 0, "arguments": ""},
            {"step": 5, "index": 0},
        ]
    )

    assert calls[0].arguments == '{"page": 1}'
    assert [(f.step, f.text) for f in calls[0].argument_fragments] == [
        (2, ""),
        (3, "{"),
        (4, '"page": 1}'),
        (5, ""),
    ]


def test_unicode_and_escaped_quotes_survive_assembly_across_fragments() -> None:
    calls = assemble(
        [
            {"step": 1, "index": 0, "name": "search"},
            {"step": 2, "index": 0, "arguments": '{"q": "naïve \\"too'},
            {"step": 3, "index": 0, "arguments": 'ls\\" ☕"}'},
        ]
    )

    assert calls[0].arguments == '{"q": "naïve \\"tools\\" ☕"}'


@pytest.mark.parametrize(
    "bad_event",
    [
        {"step": "1", "index": 0},
        {"step": 0, "index": 0},
        {"step": True, "index": 0},
        {"step": 1, "index": "0"},
        {"step": 1, "index": -1},
        {"step": 1, "index": False},
        {"step": 1, "index": 0, "arguments": {}},
        {"step": 1, "index": 0, "name": 42},
        {"step": 1, "index": 0, "arguments": 42},
    ],
)
def test_mapping_events_are_validated_without_coercion(bad_event) -> None:
    with pytest.raises(ValueError):
        assemble([bad_event])
