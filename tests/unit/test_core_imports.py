from __future__ import annotations

import subprocess
import sys


def test_core_imports_without_torch_vllm_or_network() -> None:
    code = (
        "import sys\n"
        "import toolcall_replay.cli\n"
        "import toolcall_replay.trace\n"
        "import toolcall_replay.assemble\n"
        "import toolcall_replay.compare\n"
        "assert 'vllm' not in sys.modules, 'vllm imported by core'\n"
        "assert 'torch' not in sys.modules, 'torch imported by core'\n"
        "assert 'transformers' not in sys.modules, 'transformers imported by core'\n"
        "print('ok')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_pyproject_keeps_vllm_out_of_core_dependencies() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    core = text.split("[dependency-groups]")[0]
    assert "vllm" not in core.lower()
    assert "torch" not in core.lower()
    assert "pydantic" in core.lower()
    assert "jsonschema" in core.lower()
    assert 'requires-python = ">=3.12' in core
