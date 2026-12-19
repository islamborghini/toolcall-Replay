from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "fixtures" / "qwen3"
READ_PDF = FIXTURES / "read_pdf.json"
READ_PDF_PASSING = FIXTURES / "read_pdf_passing.json"
READ_PDF_STRING_PAGE = FIXTURES / "read_pdf_string_page.json"
INTERLEAVED = FIXTURES / "interleaved.json"
RUNS = REPO_ROOT / "runs"

DEFAULT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_pdf",
            "parameters": {
                "type": "object",
                "properties": {"page": {"type": "integer"}},
            },
        },
    }
]

DEFAULT_EXPECTED = [{"index": 0, "name": "read_pdf", "arguments": {"page": 1}}]

_UNSET = object()


def default_chunks(count: int = 5) -> list[dict[str, Any]]:
    chunks = [{"text": f"step-{i}", "ids": [i]} for i in range(1, count)]
    chunks.append({"text": "", "ids": [count], "finished": True})
    return chunks


def make_trace_dict(
    observed: list[dict[str, Any]] | None,
    *,
    expected: Any = _UNSET,
    tools: list[dict[str, Any]] | None = None,
    chunks: list[dict[str, Any]] | None = None,
    kind: str = "synthetic",
    **overrides: Any,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": 1,
        "source": "synthetic unit test",
        "kind": kind,
        "engine": {"name": "vllm", "reported_version": "test", "parser": "qwen3_coder"},
        "tokenizer": {"kind": "stub", "vocab": {"<tool_call>": 248058, "</tool_call>": 248059}},
        "request": {
            "model": "dummy",
            "messages": [],
            "tool_choice": "auto",
            "tools": copy.deepcopy(DEFAULT_TOOLS) if tools is None else tools,
        },
        "chunks": default_chunks() if chunks is None else chunks,
        "observed": observed,
        "expected": copy.deepcopy(DEFAULT_EXPECTED) if expected is _UNSET else expected,
    }
    data.update(overrides)
    return data


def load_fixture(path: Path = READ_PDF) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> Path:
    Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return Path(path)


def subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src if not existing else src + os.pathsep + existing
    return env


def run_cli(*args: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "toolcall_replay", *(str(a) for a in args)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
        env=subprocess_env(),
    )
