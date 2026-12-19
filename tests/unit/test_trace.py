from __future__ import annotations

import copy

import pytest

from support import READ_PDF, load_fixture, make_trace_dict, write_json
from toolcall_replay.assemble import assemble
from toolcall_replay.trace import TraceError, load_trace, trace_from_dict


def test_fixture_loads_verbatim_from_disk() -> None:
    trace = load_trace(READ_PDF)

    assert trace.schema_version == 1
    assert trace.kind == "parser_fixture"
    assert trace.source == "https://github.com/vllm-project/vllm/issues/45256"
    assert trace.engine.name == "vllm"
    assert trace.engine.reported_version == "0.22.1"
    assert trace.engine.parser == "qwen3_coder"
    assert trace.tokenizer.vocab == {"<tool_call>": 248058, "</tool_call>": 248059}
    assert trace.request.tools[0].function.name == "read_pdf"
    assert len(trace.chunks) == 5
    assert trace.chunks[0].text == "\n\n<tool_call>"
    assert trace.chunks[0].ids == [271, 248058]
    assert trace.chunks[3].text == "parameter>\n</function>\n</tool_call>"
    assert trace.chunks[4].text == ""
    assert trace.chunks[4].ids == [248046]
    assert trace.chunks[4].finished is True
    assert trace.is_complete is True
    assert [(e.step, e.index) for e in trace.observed] == [(2, 0), (3, 0), (4, 0)]
    assert trace.observed[0].name == "read_pdf"
    assert trace.observed[0].arguments == ""
    assert trace.expected is not None
    assert trace.expected[0].arguments == {"page": 1}


def test_missing_finish_event_is_incomplete_not_invalid() -> None:
    data = load_fixture()
    del data["chunks"][-1]["finished"]

    trace = trace_from_dict(data)

    assert trace.is_complete is False


def test_unsupported_schema_version_is_rejected() -> None:
    data = load_fixture()
    data["schema_version"] = 2

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "UNSUPPORTED_SCHEMA_VERSION"


def test_missing_schema_version_is_invalid() -> None:
    data = load_fixture()
    del data["schema_version"]

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"


@pytest.mark.parametrize("bad_version", [1.0, "1", True, None])
def test_schema_version_must_be_the_integer_one(bad_version) -> None:
    data = load_fixture()
    data["schema_version"] = bad_version

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"
    assert "schema_version" in excinfo.value.message


def test_missing_kind_is_rejected() -> None:
    data = load_fixture()
    del data["kind"]

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"
    assert "kind" in excinfo.value.message


def test_non_standard_json_constants_in_trace_file_are_rejected(tmp_path) -> None:
    raw = READ_PDF.read_text(encoding="utf-8").replace(
        '"messages": []', '"messages": [NaN]'
    )
    path = tmp_path / "nan.json"
    path.write_text(raw, encoding="utf-8")

    with pytest.raises(TraceError) as excinfo:
        load_trace(path)

    assert excinfo.value.code == "INVALID_TRACE_JSON"


def test_deeply_nested_trace_file_is_rejected(tmp_path) -> None:
    path = tmp_path / "deep.json"
    path.write_text("[" * 100000 + "]" * 100000, encoding="utf-8")

    with pytest.raises(TraceError) as excinfo:
        load_trace(path)

    assert excinfo.value.code == "INVALID_TRACE_JSON"


def test_non_utf8_trace_file_is_rejected(tmp_path) -> None:
    path = tmp_path / "binary.json"
    path.write_bytes(b"\xff\xfe\x00\x01")

    with pytest.raises(TraceError) as excinfo:
        load_trace(path)

    assert excinfo.value.code == "INVALID_TRACE_JSON"


def test_truncated_json_file_is_rejected(tmp_path) -> None:
    path = tmp_path / "truncated.json"
    path.write_text('{"schema_version": 1, "chunks": [', encoding="utf-8")

    with pytest.raises(TraceError) as excinfo:
        load_trace(path)

    assert excinfo.value.code == "INVALID_TRACE_JSON"


def test_missing_file_is_rejected(tmp_path) -> None:
    with pytest.raises(TraceError) as excinfo:
        load_trace(tmp_path / "nope.json")

    assert excinfo.value.code == "TRACE_NOT_FOUND"


def test_negative_call_index_is_rejected() -> None:
    data = load_fixture()
    data["observed"][0]["index"] = -1

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"
    assert "index" in excinfo.value.message.lower()


def test_non_contiguous_call_indexes_are_rejected() -> None:
    data = load_fixture()
    for event in data["observed"]:
        event["index"] = 1

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"
    assert "index" in excinfo.value.message.lower()


def test_step_outside_chunk_range_is_rejected() -> None:
    data = load_fixture()
    data["observed"][0]["step"] = 0
    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)
    assert excinfo.value.code == "INVALID_TRACE"
    assert "step" in excinfo.value.message.lower()

    data = load_fixture()
    data["observed"][-1]["step"] = 6
    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)
    assert excinfo.value.code == "INVALID_TRACE"
    assert "step" in excinfo.value.message.lower()


def test_observed_events_must_be_in_step_order() -> None:
    data = load_fixture()
    data["observed"][1]["step"] = 5
    data["observed"][2]["step"] = 3

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"
    assert "step" in excinfo.value.message.lower()


def test_expected_indexes_must_be_zero_based_and_in_order() -> None:
    data = load_fixture()
    data["expected"] = [
        {"index": 1, "name": "a", "arguments": {}},
        {"index": 0, "name": "b", "arguments": {}},
    ]

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"
    assert "expected" in excinfo.value.message.lower()


def test_finished_flag_before_final_chunk_is_rejected() -> None:
    data = load_fixture()
    data["chunks"][1]["finished"] = True

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"
    assert "finished" in excinfo.value.message.lower()


def test_token_ids_must_be_non_negative_integers() -> None:
    for bad_id in ("248058", True, 1.5, -3):
        data = load_fixture()
        data["chunks"][0]["ids"] = [bad_id]
        with pytest.raises(TraceError) as excinfo:
            trace_from_dict(data)
        assert excinfo.value.code == "INVALID_TRACE"


def test_server_generated_call_ids_are_kept_but_ignored_by_assembly() -> None:
    data = load_fixture()
    data["observed"][0]["id"] = "call_abc123"
    data["observed"][0]["type"] = "function"

    trace = trace_from_dict(data)
    calls = assemble(trace.observed)

    assert trace.observed[0].id == "call_abc123"
    assert calls[0].name == "read_pdf"
    assert calls[0].arguments == '{"page": 1'


def test_observed_fragments_must_be_strings_or_null() -> None:
    data = load_fixture()
    data["observed"][0]["arguments"] = {}

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"


def test_unknown_top_level_field_is_rejected() -> None:
    data = load_fixture()
    data["unexpected"] = 1

    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)

    assert excinfo.value.code == "INVALID_TRACE"


def test_text_and_empty_fragments_are_preserved_exactly() -> None:
    data = make_trace_dict(
        [
            {"step": 1, "index": 0, "name": "", "arguments": ""},
            {"step": 2, "index": 0, "arguments": " \n\t "},
        ],
        chunks=[
            {"text": " \n\t ", "ids": [1]},
            {"text": "", "ids": [2], "finished": True},
        ],
    )

    trace = trace_from_dict(data)

    assert trace.chunks[0].text == " \n\t "
    assert trace.chunks[1].text == ""
    assert trace.observed[0].name == ""
    assert trace.observed[0].arguments == ""
    assert trace.observed[1].arguments == " \n\t "


def test_missing_observed_is_allowed_by_the_loader() -> None:
    data = load_fixture()
    data["observed"] = None

    trace = trace_from_dict(data)

    assert trace.observed is None


def test_empty_observed_list_is_distinct_from_missing_observed() -> None:
    data = load_fixture()
    data["observed"] = []
    data["expected"] = []

    trace = trace_from_dict(data)

    assert trace.observed == []
    assert trace.observed is not None


def test_fixture_round_trip_does_not_mutate_input() -> None:
    data = copy.deepcopy(load_fixture())
    snapshot = copy.deepcopy(data)
    trace_from_dict(data)
    assert data == snapshot


def test_trace_from_invalid_json_file_type(tmp_path) -> None:
    path = write_json(tmp_path / "list.json", [1, 2, 3])
    with pytest.raises(TraceError) as excinfo:
        load_trace(path)
    assert excinfo.value.code == "INVALID_TRACE"
