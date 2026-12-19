from __future__ import annotations

import copy
import importlib.metadata
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from support import (
    READ_PDF,
    REPO_ROOT,
    load_fixture,
    make_trace_dict,
    run_cli,
    write_json,
)
from toolcall_replay.runner import WorkerError, _contains_non_finite, run_worker
from toolcall_replay.trace import TraceError, load_trace, trace_from_dict

COMMIT = "0decac0d96c42b49572498019f0a0e3600f50398"
REPO_URL = "https://github.com/vllm-project/vllm.git"
SCRIPT_PATH = REPO_ROOT / "scripts" / "record_legacy_run.py"
ADAPTER_SCRIPT_PATH = REPO_ROOT / "adapters" / "vllm_legacy.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def emit(result: dict, exit_code: int = 0) -> str:
    return (
        "import json\n"
        f"print(json.dumps({result!r}))\n"
        f"raise SystemExit({exit_code})\n"
    )


def test_replay_timeout_too_large_rejected_before_worker(tmp_path) -> None:
    sentinel = tmp_path / "worker-ran"
    adapter = tmp_path / "sentinel_adapter.py"
    adapter.write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n",
        encoding="utf-8",
    )

    proc = run_cli(
        "replay",
        READ_PDF,
        "--python",
        sys.executable,
        "--adapter",
        adapter,
        "--timeout",
        "1e308",
        "--json",
    )

    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "timeout must be" in proc.stderr
    assert not sentinel.exists()


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), 1e308, True])
def test_run_worker_rejects_invalid_timeout_values(tmp_path, timeout) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text("pass\n", encoding="utf-8")

    with pytest.raises(WorkerError) as excinfo:
        run_worker({}, python=sys.executable, adapter=adapter, timeout=timeout)

    assert excinfo.value.code == "INVALID_ARGUMENT"


def test_run_worker_sends_surrogate_payload_as_ascii_json(tmp_path) -> None:
    adapter = tmp_path / "echo_len.py"
    adapter.write_text(
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "print(json.dumps({'ok': True, 'finish_status': 'completed', 'events': [], "
        "'fingerprint': {'chunks': len(payload['chunks'])}}))\n",
        encoding="utf-8",
    )
    trace = trace_from_dict(
        make_trace_dict(
            [],
            expected=None,
            chunks=[{"text": "step \ud800", "ids": [1], "finished": True}],
        )
    )
    from toolcall_replay.runner import build_probe_payload

    run = run_worker(
        build_probe_payload(trace), python=sys.executable, adapter=adapter
    )

    assert run["ok"] is True
    assert run["fingerprint"] == {"chunks": 1}


def test_run_worker_handles_non_utf8_worker_stderr(tmp_path) -> None:
    adapter = tmp_path / "binary_stderr.py"
    adapter.write_text(
        "import os\nos.write(2, b'\\xff\\xfe')\nraise SystemExit(2)\n",
        encoding="utf-8",
    )

    with pytest.raises(WorkerError) as excinfo:
        run_worker({}, python=sys.executable, adapter=adapter)

    assert excinfo.value.code == "ADAPTER_ERROR"
    assert "worker exited with status 2" in excinfo.value.message
    assert "\ufffd" in excinfo.value.stderr


def test_worker_deeply_nested_fingerprint_does_not_crash(tmp_path) -> None:
    adapter = tmp_path / "deep_fingerprint.py"
    adapter.write_text(
        "import json\n"
        "nested = []\n"
        "for _ in range(600):\n"
        "    nested = [nested]\n"
        "print(json.dumps({'ok': True, 'finish_status': 'completed', 'events': [], "
        "'fingerprint': {'x': nested}}))\n",
        encoding="utf-8",
    )

    run = run_worker({}, python=sys.executable, adapter=adapter)

    assert run["ok"] is True
    assert run["fingerprint"]["x"]
    deep = []
    for _ in range(5000):
        deep = [deep]
    assert _contains_non_finite(deep) is False


def test_replay_parser_exception_with_malformed_partial_events(tmp_path) -> None:
    adapter = tmp_path / "bad_partial.py"
    adapter.write_text(
        emit(
            {
                "ok": False,
                "finish_status": "error",
                "events": [1, "x"],
                "content_events": [],
                "error": {
                    "type": "ValueError",
                    "message": "boom",
                    "stage": "extract_tool_calls_streaming",
                    "step": 2,
                },
            }
        ),
        encoding="utf-8",
    )

    proc = run_cli(
        "replay",
        READ_PDF,
        "--python",
        sys.executable,
        "--adapter",
        adapter,
        "--json",
    )

    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert proc.stderr == ""
    result = json.loads(proc.stdout)
    assert [f["code"] for f in result["findings"]] == ["PARSER_EXCEPTION"]
    assert result["exit_code"] == 1
    assert result["replay"]["events"] == [1, "x"]
    assert result["replay"]["recorded_observation_match"] is None


def test_overflow_number_literal_in_trace_is_rejected(tmp_path) -> None:
    raw = READ_PDF.read_text(encoding="utf-8")
    needle = '"arguments": {"page": 1}}]'
    assert needle in raw
    path = tmp_path / "overflow.json"
    path.write_text(
        raw.replace(needle, '"arguments": {"page": 1, "extra": 1e400}}]'),
        encoding="utf-8",
    )

    with pytest.raises(TraceError) as excinfo:
        load_trace(path)
    assert excinfo.value.code == "INVALID_TRACE_JSON"

    proc = run_cli("inspect", "--json", path)
    assert proc.returncode == 2
    result = json.loads(proc.stdout)
    assert result["status"] == "invalid"
    assert result["error"]["code"] == "INVALID_TRACE_JSON"

    replay = run_cli(
        "replay",
        path,
        "--python",
        "/nonexistent/python",
        "--adapter",
        "/nonexistent/adapter.py",
        "--json",
    )
    assert replay.returncode == 2
    replay_result = json.loads(replay.stdout)
    assert replay_result["command"] == "replay"
    assert replay_result["error"]["code"] == "INVALID_TRACE_JSON"

    data = load_fixture()
    data["expected"][0]["arguments"]["extra"] = float("inf")
    with pytest.raises(TraceError) as excinfo:
        trace_from_dict(data)
    assert excinfo.value.code == "INVALID_TRACE"


def test_lock_builder_keeps_vllm_prefixed_packages() -> None:
    script = load_module(SCRIPT_PATH, "record_legacy_run_vllm_prefix_test")
    freeze = "\n".join(
        [
            "-e file:///tmp/vllm-checkout",
            "vllm @ file:///tmp/vllm-checkout",
            "vllm==0.22.1+cpu",
            "vllm-flash-attn==0.1.0",
            "vllm.env==1.2.3",
            "pydantic==2.14.4",
        ]
    )
    fingerprint = {
        "python": "3.12.12",
        "platform": "Linux-test",
        "vllm_commit": COMMIT,
        "vllm_distribution_version": "0.22.1+cpu",
        "vllm_version": "0.22.1",
    }

    lock = script.build_lock_text(fingerprint, freeze)
    active = [
        line
        for line in lock.splitlines()
        if line.strip() and not line.startswith("#")
    ]

    assert active.count(script.VLLM_REQUIREMENT) == 1
    assert "vllm-flash-attn==0.1.0" in active
    assert "vllm.env==1.2.3" in active
    assert "pydantic==2.14.4" in active
    assert "vllm==0.22.1+cpu" not in active


def test_record_script_validates_lock_before_writing_any_output(tmp_path, monkeypatch, capsys) -> None:
    script = load_module(SCRIPT_PATH, "record_legacy_run_write_order_test")
    out_dir = tmp_path / "out"
    monkeypatch.setattr(script, "OUT_DIR", out_dir)
    monkeypatch.setattr(script, "freeze_output", lambda: "pydantic==2.14.4\n")

    fixture = load_fixture()
    events = copy.deepcopy(fixture["observed"])
    base_fingerprint = {
        "python": "3.12.12",
        "platform": "TestOS",
        "vllm_version": "0.22.1",
        "vllm_distribution_version": "0.22.1+cpu",
        "vllm_commit": "0" * 40,
        "vllm_repo_remote": REPO_URL,
    }

    def fake_run_worker(payload, **kwargs):
        return {
            "ok": True,
            "adapter": "vllm_legacy",
            "interface": "extract_tool_calls_streaming",
            "parser": "qwen3_coder",
            "finish_status": "completed",
            "events": copy.deepcopy(events),
            "content_events": [],
            "fingerprint": copy.deepcopy(base_fingerprint),
            "error": None,
        }

    monkeypatch.setattr(script, "run_worker", fake_run_worker)

    with pytest.raises(SystemExit):
        script.main()
    assert not (out_dir / "read_pdf.json").exists()
    assert not (out_dir / "requirements.lock").exists()

    base_fingerprint["vllm_commit"] = COMMIT
    assert script.main() == 0
    assert (out_dir / "read_pdf.json").exists()
    assert (out_dir / "requirements.lock").exists()
    lock = (out_dir / "requirements.lock").read_text(encoding="utf-8")
    assert script.VLLM_REQUIREMENT in lock
    capsys.readouterr()


def test_adapter_fingerprint_falls_back_to_direct_url(tmp_path, monkeypatch) -> None:
    adapter = load_module(ADAPTER_SCRIPT_PATH, "vllm_legacy_adapter_fp_test")
    monkeypatch.setattr(adapter, "_git", lambda *args: None)
    monkeypatch.setattr(adapter, "_direct_url_vcs", lambda: (COMMIT, REPO_URL))
    monkeypatch.setattr(adapter, "_distribution_version", lambda: "0.22.1+cpu")

    class DummyParser:
        pass

    fake_vllm = types.SimpleNamespace(
        __file__=str(tmp_path / "site-packages" / "vllm" / "__init__.py"),
        __version__="0.22.1",
    )

    fingerprint = adapter._fingerprint(DummyParser, fake_vllm)

    assert fingerprint["vllm_commit"] == COMMIT
    assert fingerprint["vllm_repo_remote"] == REPO_URL
    assert fingerprint["vllm_worktree_dirty"] is None
    assert fingerprint["vllm_version"] == "0.22.1"
    assert fingerprint["vllm_distribution_version"] == "0.22.1+cpu"

    class FakeDist:
        def __init__(self, payload):
            self.payload = payload

        def read_text(self, name):
            assert name == "direct_url.json"
            return self.payload

    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: FakeDist(
            json.dumps(
                {"url": REPO_URL, "vcs_info": {"vcs": "git", "commit_id": COMMIT}}
            )
        ),
    )
    assert adapter._direct_url_vcs() == (COMMIT, REPO_URL)

    monkeypatch.setattr(
        importlib.metadata,
        "distribution",
        lambda name: FakeDist(json.dumps({"url": f"git+{REPO_URL}@{COMMIT}"})),
    )
    assert adapter._direct_url_vcs() == (COMMIT, REPO_URL)
