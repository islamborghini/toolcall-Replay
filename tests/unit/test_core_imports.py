from __future__ import annotations

import subprocess
import sys
import tomllib

from support import REPO_ROOT, subprocess_env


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
        cwd=REPO_ROOT,
        env=subprocess_env(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_pyproject_keeps_vllm_out_of_core_dependencies() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]

    dependencies = [dep.lower() for dep in project["dependencies"]]
    optional = [
        dep.lower()
        for group in project.get("optional-dependencies", {}).values()
        for dep in group
    ]
    for dep in dependencies + optional:
        assert not dep.startswith(("vllm", "torch")), dep
        assert "vllm" not in dep and "torch" not in dep, dep
    assert any(dep.startswith("pydantic") for dep in dependencies)
    assert any(dep.startswith("jsonschema") for dep in dependencies)
    assert project["requires-python"].startswith(">=3.12")
    assert project["scripts"]["toolcall-replay"] == "toolcall_replay.cli:main"
