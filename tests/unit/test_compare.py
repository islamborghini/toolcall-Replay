from __future__ import annotations

from support import (
    READ_PDF,
    READ_PDF_PASSING,
    READ_PDF_STRING_PAGE,
    load_fixture,
    make_trace_dict,
)
from toolcall_replay.compare import inspect_trace
from toolcall_replay.trace import load_trace, trace_from_dict


def codes(result: dict) -> list[str]:
    return [f["code"] for f in result["findings"]]


def test_published_failure_is_a_malformed_arguments_mismatch() -> None:
    trace = load_trace(READ_PDF)

    result = inspect_trace(trace, path=str(READ_PDF))

    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert result["evidence"] == "recorded"
    assert result["error"] is None

    assert result["trace"]["path"] == str(READ_PDF)
    assert result["trace"]["steps"] == 5
    assert result["trace"]["complete"] is True
    assert result["trace"]["engine"]["reported_version"] == "0.22.1"

    assert result["checks"]["completion"]["status"] == "pass"
    assert result["checks"]["tool_count"]["status"] == "pass"
    assert result["checks"]["names"]["status"] == "pass"
    assert result["checks"]["json"]["status"] == "fail"
    assert result["checks"]["schema"]["status"] == "skipped"
    assert result["checks"]["expected_values"]["status"] == "skipped"

    assert len(result["calls"]) == 1
    call = result["calls"][0]
    assert call["index"] == 0
    assert call["name"] == "read_pdf"
    assert call["arguments"] == '{"page": 1'
    assert call["expected"] == {"index": 0, "name": "read_pdf", "arguments": {"page": 1}}
    assert call["checks"] == {
        "name": "pass",
        "json": "fail",
        "schema": "skipped",
        "expected_values": "skipped",
    }
    assert call["json"]["valid"] is False
    assert call["json"]["parsed"] is False
    assert call["json"]["value"] is None
    assert call["json"]["reason"] == "syntax"
    assert "Expecting" in call["json"]["error"]
    assert call["schema"]["status"] == "skipped"
    assert call["expected_values"]["status"] == "skipped"
    assert call["argument_fragments"] == [
        {"step": 2, "text": ""},
        {"step": 3, "text": "{"},
        {"step": 4, "text": '"page": 1'},
    ]

    assert codes(result) == ["INVALID_ARGUMENT_JSON"]
    finding = result["findings"][0]
    assert finding["index"] == 0
    assert finding["step"] == 4
    assert finding["details"]["arguments"] == '{"page": 1'
    assert finding["details"]["reason"] == "syntax"
    assert "SCHEMA_MISMATCH" not in codes(result)


def test_passing_control_with_closing_brace_and_integer_passes() -> None:
    trace = load_trace(READ_PDF_PASSING)

    result = inspect_trace(trace, path=str(READ_PDF_PASSING))

    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["findings"] == []
    assert result["evidence"] == "synthetic"
    assert all(check["status"] == "pass" for check in result["checks"].values())

    call = result["calls"][0]
    assert call["arguments"] == '{"page": 1}'
    assert call["json"]["valid"] is True
    assert call["json"]["value"] == {"page": 1}
    assert type(call["json"]["value"]["page"]) is int
    assert call["schema"]["status"] == "pass"
    assert call["schema"]["errors"] == []
    assert call["schema"]["tool"] == "read_pdf"
    assert call["expected_values"]["status"] == "pass"
    assert call["checks"] == {
        "name": "pass",
        "json": "pass",
        "schema": "pass",
        "expected_values": "pass",
    }


def test_string_page_reports_schema_and_expected_value_separately() -> None:
    trace = load_trace(READ_PDF_STRING_PAGE)

    result = inspect_trace(trace, path=str(READ_PDF_STRING_PAGE))

    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert "INVALID_ARGUMENT_JSON" not in codes(result)
    assert codes(result) == ["SCHEMA_MISMATCH", "EXPECTED_VALUE_MISMATCH"]

    call = result["calls"][0]
    assert call["json"]["valid"] is True
    assert call["json"]["value"] == {"page": "1"}
    assert type(call["json"]["value"]["page"]) is str
    assert call["checks"]["json"] == "pass"
    assert call["checks"]["schema"] == "fail"
    assert call["checks"]["expected_values"] == "fail"

    schema_finding = result["findings"][0]
    assert schema_finding["details"]["errors"] == [
        {
            "path": "$.page",
            "message": "'1' is not of type 'integer'",
            "validator": "type",
        }
    ]

    value_finding = result["findings"][1]
    assert value_finding["details"]["diffs"] == [
        {
            "path": "$.page",
            "kind": "type",
            "expected": 1,
            "expected_type": "integer",
            "actual": "1",
            "actual_type": "string",
        }
    ]


def test_missing_call_is_reported() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_pdf",
                "parameters": {"type": "object", "properties": {"page": {"type": "integer"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
    ]
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf"},
                {"step": 3, "index": 0, "arguments": '{"page": 1}'},
            ],
            tools=tools,
            expected=[
                {"index": 0, "name": "read_pdf", "arguments": {"page": 1}},
                {"index": 1, "name": "search", "arguments": {"query": "x"}},
            ],
        )
    )

    result = inspect_trace(trace)

    assert result["status"] == "fail"
    assert result["exit_code"] == 1
    assert codes(result) == ["MISSING_CALL"]
    assert result["findings"][0]["index"] == 1
    assert result["findings"][0]["step"] is None
    assert result["checks"]["tool_count"]["status"] == "fail"
    assert result["checks"]["names"]["status"] == "skipped"
    assert result["checks"]["expected_values"]["status"] == "skipped"
    assert "missing" in result["checks"]["names"]["detail"]
    assert len(result["calls"]) == 1


def test_no_expected_calls_with_emitted_call_does_not_report_names_pass() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf"},
                {"step": 3, "index": 0, "arguments": '{"page": 1}'},
            ],
            expected=[],
        )
    )

    result = inspect_trace(trace)

    assert "UNEXPECTED_CALL" in codes(result)
    assert result["checks"]["tool_count"]["status"] == "fail"
    assert result["checks"]["names"]["status"] == "skipped"
    assert result["checks"]["expected_values"]["status"] == "skipped"
    assert "expected no calls" in result["checks"]["tool_count"]["detail"]


def test_unexpected_call_is_reported() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf", "arguments": '{"page": 1}'},
                {"step": 3, "index": 1, "name": "read_pdf", "arguments": '{"page": 2}'},
            ]
        )
    )

    result = inspect_trace(trace)

    assert result["status"] == "fail"
    assert "UNEXPECTED_CALL" in codes(result)
    assert result["checks"]["tool_count"]["status"] == "fail"
    extra = [f for f in result["findings"] if f["code"] == "UNEXPECTED_CALL"][0]
    assert extra["index"] == 1


def test_emitted_undeclared_tool_reports_name_mismatch_and_unknown_tool() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdfx"},
                {"step": 3, "index": 0, "arguments": '{"page": 1}'},
            ]
        )
    )

    result = inspect_trace(trace)

    assert result["status"] == "fail"
    assert codes(result) == ["NAME_MISMATCH", "UNKNOWN_TOOL"]
    assert result["checks"]["names"]["status"] == "fail"
    assert result["checks"]["json"]["status"] == "pass"
    assert result["checks"]["schema"]["status"] == "fail"
    assert result["checks"]["expected_values"]["status"] == "pass"
    assert result["calls"][0]["schema"]["tool"] == "read_pdfx"
    assert result["findings"][1]["details"]["tool"] == "read_pdfx"


def test_schema_is_selected_by_emitted_name_not_expected_name() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_pdf",
                "parameters": {"type": "object", "properties": {"page": {"type": "integer"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
    ]
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "search"},
                {"step": 3, "index": 0, "arguments": '{"page": 1}'},
            ],
            tools=tools,
            expected=[{"index": 0, "name": "read_pdf", "arguments": {"page": 1}}],
        )
    )

    result = inspect_trace(trace)

    assert codes(result) == ["NAME_MISMATCH", "SCHEMA_MISMATCH"]
    call = result["calls"][0]
    assert call["schema"]["tool"] == "search"
    assert call["schema"]["errors"][0]["validator"] == "required"
    assert call["checks"]["expected_values"] == "pass"


def test_missing_name_skips_schema_selection_but_still_checks_json() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "arguments": '{"page": 1}'},
            ]
        )
    )

    result = inspect_trace(trace)

    assert codes(result) == ["NAME_MISMATCH"]
    call = result["calls"][0]
    assert call["checks"]["name"] == "fail"
    assert call["checks"]["json"] == "pass"
    assert call["checks"]["schema"] == "skipped"
    assert call["schema"]["tool"] is None
    assert "no usable tool name" in call["schema"]["reason"]
    assert result["checks"]["schema"]["status"] == "skipped"


def test_expected_value_mismatch_with_valid_schema() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf"},
                {"step": 3, "index": 0, "arguments": '{"page": 2}'},
            ]
        )
    )

    result = inspect_trace(trace)

    assert result["status"] == "fail"
    assert codes(result) == ["EXPECTED_VALUE_MISMATCH"]
    assert result["checks"]["schema"]["status"] == "pass"
    assert result["checks"]["expected_values"]["status"] == "fail"
    assert result["findings"][0]["details"]["diffs"] == [
        {
            "path": "$.page",
            "kind": "value",
            "expected": 1,
            "expected_type": "integer",
            "actual": 2,
            "actual_type": "integer",
        }
    ]


def test_required_schema_property_is_checked_without_expected() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_pdf",
                "parameters": {
                    "type": "object",
                    "properties": {"page": {"type": "integer"}},
                    "required": ["page"],
                },
            },
        }
    ]
    trace = trace_from_dict(
        make_trace_dict(
            [{"step": 2, "index": 0, "name": "read_pdf", "arguments": "{}"}],
            tools=tools,
            expected=None,
        )
    )

    result = inspect_trace(trace)

    assert result["status"] == "fail"
    assert codes(result) == ["SCHEMA_MISMATCH"]
    assert result["checks"]["tool_count"]["status"] == "skipped"
    assert result["checks"]["names"]["status"] == "skipped"
    assert result["checks"]["json"]["status"] == "pass"
    assert result["checks"]["schema"]["status"] == "fail"
    assert result["checks"]["expected_values"]["status"] == "skipped"
    assert result["findings"][0]["details"]["errors"][0]["validator"] == "required"


def test_empty_object_arguments_pass_when_expected_is_empty_object() -> None:
    tools = [
        {
            "type": "function",
            "function": {"name": "noop", "parameters": {"type": "object"}},
        }
    ]
    trace = trace_from_dict(
        make_trace_dict(
            [{"step": 1, "index": 0, "name": "noop", "arguments": "{}"}],
            tools=tools,
            expected=[{"index": 0, "name": "noop", "arguments": {}}],
        )
    )

    result = inspect_trace(trace)

    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["calls"][0]["json"]["value"] == {}
    assert result["checks"]["expected_values"]["status"] == "pass"


def test_absent_arguments_fragment_is_distinct_from_empty_and_empty_object() -> None:
    tools = [
        {
            "type": "function",
            "function": {"name": "noop", "parameters": {"type": "object"}},
        }
    ]
    expected = [{"index": 0, "name": "noop", "arguments": {}}]

    absent = trace_from_dict(
        make_trace_dict(
            [{"step": 1, "index": 0, "name": "noop"}],
            tools=tools,
            expected=expected,
        )
    )
    result = inspect_trace(absent)
    assert codes(result) == ["INVALID_ARGUMENT_JSON"]
    assert result["calls"][0]["json"]["reason"] == "absent"
    assert result["calls"][0]["json"]["error"] == "no arguments fragment was emitted"
    assert result["calls"][0]["argument_fragments"] == []

    empty = trace_from_dict(
        make_trace_dict(
            [{"step": 1, "index": 0, "name": "noop", "arguments": ""}],
            tools=tools,
            expected=expected,
        )
    )
    result = inspect_trace(empty)
    assert codes(result) == ["INVALID_ARGUMENT_JSON"]
    assert result["calls"][0]["json"]["reason"] == "empty"
    assert result["calls"][0]["json"]["error"] == "arguments fragment is empty"
    assert result["calls"][0]["argument_fragments"] == [{"step": 1, "text": ""}]


def test_valid_json_that_is_not_an_object_is_rejected() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf"},
                {"step": 3, "index": 0, "arguments": "[1, 2]"},
            ]
        )
    )

    result = inspect_trace(trace)

    assert codes(result) == ["INVALID_ARGUMENT_JSON"]
    call = result["calls"][0]
    assert call["json"]["reason"] == "not_object"
    assert call["json"]["parsed"] is True
    assert call["json"]["valid"] is False
    assert call["json"]["value"] == [1, 2]
    assert call["checks"]["schema"] == "skipped"
    assert call["checks"]["expected_values"] == "skipped"


def test_incomplete_trace_is_not_evaluated_as_final() -> None:
    data = load_fixture()
    del data["chunks"][-1]["finished"]
    trace = trace_from_dict(data)

    result = inspect_trace(trace, path="incomplete.json")

    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["error"]["code"] == "INCOMPLETE_TRACE"
    assert result["checks"]["completion"]["status"] == "fail"
    assert result["findings"] == []
    assert result["trace"]["complete"] is False
    assert result["calls"][0]["arguments"] == '{"page": 1'
    assert result["calls"][0]["checks"] == {
        "name": "skipped",
        "json": "skipped",
        "schema": "skipped",
        "expected_values": "skipped",
    }
    assert result["calls"][0]["json"]["reason"] == "incomplete"


def test_missing_observed_layer_is_insufficient_evidence() -> None:
    data = load_fixture()
    data["observed"] = None
    trace = trace_from_dict(data)

    result = inspect_trace(trace, path="no-observed.json")

    assert result["status"] == "incomplete"
    assert result["exit_code"] == 2
    assert result["evidence"] == "none"
    assert result["error"]["code"] == "MISSING_OBSERVED_FRAGMENTS"
    assert "insufficient evidence" in result["error"]["message"].lower()
    assert result["findings"] == []
    assert result["calls"] == []


def test_expected_omitted_still_validates_json_and_schema() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf"},
                {"step": 3, "index": 0, "arguments": '{"page": 1}'},
            ],
            expected=None,
        )
    )

    result = inspect_trace(trace)

    assert result["status"] == "pass"
    assert result["checks"]["tool_count"]["status"] == "skipped"
    assert result["checks"]["names"]["status"] == "skipped"
    assert result["checks"]["json"]["status"] == "pass"
    assert result["checks"]["schema"]["status"] == "pass"
    assert result["checks"]["expected_values"]["status"] == "skipped"


def test_empty_expected_list_accepts_trace_with_no_calls() -> None:
    trace = trace_from_dict(make_trace_dict([], expected=[]))

    result = inspect_trace(trace)

    assert result["status"] == "pass"
    assert result["exit_code"] == 0
    assert result["checks"]["tool_count"]["status"] == "pass"


def test_replayed_and_synthetic_evidence_labels() -> None:
    trace = load_trace(READ_PDF)

    replayed = inspect_trace(
        trace,
        events=trace.observed,
        evidence="replayed",
        finish_status="completed",
    )
    assert replayed["evidence"] == "replayed"
    assert replayed["status"] == "fail"
    assert replayed["checks"]["completion"]["status"] == "pass"
    assert "finish_status='completed'" in replayed["checks"]["completion"]["detail"]

    synthetic = inspect_trace(load_trace(READ_PDF_PASSING))
    assert synthetic["evidence"] == "synthetic"


def test_boolean_is_not_accepted_as_integer_and_is_not_equal_to_one() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf"},
                {"step": 3, "index": 0, "arguments": '{"page": true}'},
            ]
        )
    )

    result = inspect_trace(trace)

    assert codes(result) == ["SCHEMA_MISMATCH", "EXPECTED_VALUE_MISMATCH"]
    diff = result["findings"][1]["details"]["diffs"][0]
    assert diff["expected_type"] == "integer"
    assert diff["actual_type"] == "boolean"


def test_float_is_not_strictly_equal_to_expected_integer() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf"},
                {"step": 3, "index": 0, "arguments": '{"page": 1.0}'},
            ]
        )
    )

    result = inspect_trace(trace)

    assert codes(result) == ["EXPECTED_VALUE_MISMATCH"]
    diff = result["findings"][0]["details"]["diffs"][0]
    assert diff["expected_type"] == "integer"
    assert diff["actual_type"] == "number"


def test_expected_call_without_arguments_skips_value_check() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf"},
                {"step": 3, "index": 0, "arguments": '{"page": 1}'},
            ],
            expected=[{"index": 0, "name": "read_pdf"}],
        )
    )

    result = inspect_trace(trace)

    assert result["status"] == "pass"
    assert result["checks"]["names"]["status"] == "pass"
    assert result["checks"]["json"]["status"] == "pass"
    assert result["checks"]["schema"]["status"] == "pass"
    assert result["checks"]["expected_values"]["status"] == "skipped"
    assert result["calls"][0]["expected"] == {"index": 0, "name": "read_pdf"}
    assert (
        result["calls"][0]["expected_values"]["reason"]
        == "expected call supplies no arguments"
    )


def test_explicit_null_expected_arguments_is_still_checked() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "read_pdf"},
                {"step": 3, "index": 0, "arguments": '{"page": 1}'},
            ],
            expected=[{"index": 0, "name": "read_pdf", "arguments": None}],
        )
    )

    result = inspect_trace(trace)

    assert codes(result) == ["EXPECTED_VALUE_MISMATCH"]
    assert result["checks"]["expected_values"]["status"] == "fail"
    assert result["findings"][0]["details"]["diffs"][0]["expected_type"] == "null"


def test_unknown_tool_name_fails_schema_check() -> None:
    trace = trace_from_dict(
        make_trace_dict(
            [
                {"step": 2, "index": 0, "name": "other_tool"},
                {"step": 3, "index": 0, "arguments": "{}"},
            ],
            expected=[{"index": 0, "name": "other_tool", "arguments": {}}],
        )
    )

    result = inspect_trace(trace)

    assert codes(result) == ["UNKNOWN_TOOL"]
    assert result["calls"][0]["checks"]["name"] == "pass"
    assert result["calls"][0]["checks"]["schema"] == "fail"
