from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import InvalidRequirement, Requirement

from support import READ_PDF, REPO_ROOT, RUNS

COMMIT = "0decac0d96c42b49572498019f0a0e3600f50398"
REPO_URL = "https://github.com/vllm-project/vllm.git"
TAG = "v0.22.1"
CANONICAL_VLLM = f"vllm @ git+{REPO_URL}@{COMMIT}"

LOCK_PATH = RUNS / "vllm-0.22.1" / "requirements.lock"
ARTIFACT_PATH = RUNS / "vllm-0.22.1" / "read_pdf.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "record_legacy_run.py"

FINGERPRINT: dict[str, Any] = {
    "python": "3.12.12",
    "platform": "macOS-15.7.4-arm64-arm-64bit",
    "vllm_commit": COMMIT,
    "vllm_distribution_version": "0.22.1+cpu",
    "vllm_version": "0.22.1",
}

WINDOWS_ABS = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]")


def load_script():
    spec = importlib.util.spec_from_file_location("record_legacy_run_under_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


record_legacy_run = load_script()


def lock_text() -> str:
    return LOCK_PATH.read_text(encoding="utf-8")


def active_lines(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def validate_lock(text: str) -> list[str]:
    errors: list[str] = []
    if not text.endswith("\n"):
        errors.append("missing trailing newline")
    if "$VLLM_CHECKOUT" in text:
        errors.append("contains $VLLM_CHECKOUT")
    for marker in ("file://", "/Users/", "/private/", "/tmp/"):
        if marker in text:
            errors.append(f"contains forbidden marker {marker!r}")
    if WINDOWS_ABS.search(text):
        errors.append("contains an absolute Windows path")

    active: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("-e", "--editable")):
            errors.append(f"editable requirement: {line}")
            continue
        if line.startswith("-"):
            errors.append(f"option line: {line}")
            continue
        active.append(line)

    vllm_lines = [line for line in active if line == CANONICAL_VLLM]
    if len(vllm_lines) != 1:
        errors.append(
            f"expected canonical vllm requirement exactly once, found {len(vllm_lines)}"
        )

    seen: dict[str, str] = {}
    for line in active:
        try:
            req = Requirement(line)
        except InvalidRequirement:
            errors.append(f"unparseable requirement: {line}")
            continue
        norm = normalize_name(req.name)
        if norm in seen:
            errors.append(f"duplicate package {norm}: {seen[norm]!r} and {line!r}")
        seen[norm] = line
        if line == CANONICAL_VLLM:
            if req.name.lower() != "vllm" or req.url != f"git+{REPO_URL}@{COMMIT}":
                errors.append(f"unexpected canonical vllm requirement: {line}")
            continue
        if norm == "vllm":
            errors.append(f"additional vllm requirement: {line}")
            continue
        if req.url is not None:
            errors.append(f"non-vllm line uses a URL: {line}")
            continue
        specs = list(req.specifier)
        if len(specs) != 1 or specs[0].operator != "==":
            errors.append(f"non-vllm line is not an exact == pin: {line}")

    if not any(line != CANONICAL_VLLM for line in active):
        errors.append("no pinned requirements")
    return errors


def test_checked_in_lock_has_canonical_vllm_line_exactly_once() -> None:
    lines = active_lines(lock_text())

    assert lines.count(CANONICAL_VLLM) == 1
    assert sum(1 for line in lines if normalize_name(Requirement(line).name) == "vllm") == 1


def test_checked_in_lock_has_no_editable_or_local_path_lines() -> None:
    text = lock_text()

    for raw in text.splitlines():
        stripped = raw.strip()
        assert not stripped.startswith("-e"), raw
        assert not stripped.startswith("--editable"), raw
    assert "$VLLM_CHECKOUT" not in text
    assert "file://" not in text
    assert "/Users/" not in text
    assert "/private/" not in text
    assert "/tmp/" not in text
    assert not WINDOWS_ABS.search(text)
    assert validate_lock(text) == []


def test_checked_in_lock_requirements_parse_and_are_unique_exact_pins() -> None:
    lines = active_lines(lock_text())
    names: list[str] = []

    for line in lines:
        req = Requirement(line)
        names.append(normalize_name(req.name))
        if line == CANONICAL_VLLM:
            assert req.name == "vllm"
            assert req.url == f"git+{REPO_URL}@{COMMIT}"
        else:
            assert req.url is None
            specs = list(req.specifier)
            assert len(specs) == 1 and specs[0].operator == "==", line

    assert len(names) == len(set(names))
    assert len(lines) == 1 + 151


def test_checked_in_lock_header_has_provenance_and_drop_in_commands() -> None:
    lines = lock_text().splitlines()
    canonical_index = lines.index(CANONICAL_VLLM)
    header = lines[:canonical_index]

    assert header
    assert all(line.startswith("#") for line in header)
    joined = "\n".join(header)
    assert f"# Python {FINGERPRINT['python']} on {FINGERPRINT['platform']}." in header
    assert f"# Measured vLLM source: {REPO_URL}" in header
    assert f"#   tag {TAG} @ {COMMIT}" in header
    assert (
        "#   distribution 0.22.1+cpu (module __version__: 0.22.1), "
        "built with VLLM_TARGET_DEVICE=empty"
    ) in header
    assert "#   uv venv --python 3.12 .venv-legacy" in header
    assert (
        "#   VLLM_TARGET_DEVICE=empty uv pip install --python .venv-legacy/bin/python "
        "-r runs/vllm-0.22.1/requirements.lock"
    ) in header
    assert "editable local checkout path is not stored" in joined


def test_checked_in_lock_is_utf8_and_ends_with_newline() -> None:
    raw = LOCK_PATH.read_bytes()
    text = raw.decode("utf-8")

    assert text.endswith("\n")
    assert not text.endswith("\n\n")
    assert b"\r\n" not in raw


def test_validator_detects_unpinned_requirement() -> None:
    original = lock_text()
    mutated = original.replace("requests==2.34.2", "requests>=2")

    assert mutated != original
    errors = validate_lock(mutated)
    assert any("exact == pin" in error and "requests>=2" in error for error in errors)


def test_validator_detects_editable_checkout_line() -> None:
    mutated = lock_text() + "-e file://$VLLM_CHECKOUT\n"

    errors = validate_lock(mutated)
    assert any("editable requirement" in error for error in errors)
    assert any("$VLLM_CHECKOUT" in error for error in errors)
    assert any("file://" in error for error in errors)


def test_validator_detects_duplicate_vllm_pin() -> None:
    original = lock_text()
    mutated = original.replace(
        CANONICAL_VLLM + "\n", CANONICAL_VLLM + "\nvllm==0.22.1+cpu\n"
    )

    assert mutated != original
    errors = validate_lock(mutated)
    assert any("duplicate package vllm" in error for error in errors)
    assert any("additional vllm requirement" in error for error in errors)


def test_build_lock_text_emits_canonical_vllm_and_clean_pins() -> None:
    freeze = "\n".join(
        [
            "-e file:///Users/x/vllm",
            "vllm @ file:///Users/x/vllm",
            "vllm==0.22.1+cpu",
            "pydantic==2.14.4",
            "jsonschema==4.26.0",
        ]
    )

    lock = record_legacy_run.build_lock_text(FINGERPRINT, freeze)

    lines = active_lines(lock)
    assert lines.count(record_legacy_run.VLLM_REQUIREMENT) == 1
    assert record_legacy_run.VLLM_REQUIREMENT == CANONICAL_VLLM
    assert lines == [
        CANONICAL_VLLM,
        "pydantic==2.14.4",
        "jsonschema==4.26.0",
    ]
    assert "-e " not in lock
    assert "--editable" not in lock
    assert "file://" not in lock
    assert "/Users/" not in lock
    assert "vllm==0.22.1+cpu" not in lock
    assert lock.endswith("\n")
    assert validate_lock(lock) == []


def test_build_lock_text_rejects_wrong_commit() -> None:
    fingerprint = dict(FINGERPRINT, vllm_commit="deadbeef")

    with pytest.raises(SystemExit):
        record_legacy_run.build_lock_text(
            fingerprint, "pydantic==2.14.4\njsonschema==4.26.0\n"
        )


def test_build_lock_text_rejects_unpinned_requirement() -> None:
    with pytest.raises(SystemExit):
        record_legacy_run.build_lock_text(
            FINGERPRINT, "requests>=2\npydantic==2.14.4\n"
        )


def test_build_lock_text_rejects_empty_pin_list() -> None:
    freeze = "\n".join(
        [
            "-e file:///Users/x/vllm",
            "vllm @ file:///Users/x/vllm",
            "vllm==0.22.1+cpu",
        ]
    )

    with pytest.raises(SystemExit):
        record_legacy_run.build_lock_text(FINGERPRINT, freeze)


def test_build_lock_text_rejects_absolute_path_leak() -> None:
    with pytest.raises(SystemExit):
        record_legacy_run.build_lock_text(
            FINGERPRINT,
            "pydantic==2.14.4\njsonschema==4.26.0\n",
            platform_name="/Users/x",
        )


def test_setup_commands_use_lock_without_editable_checkout() -> None:
    commands = record_legacy_run.SETUP_COMMANDS
    lock_install = (
        "VLLM_TARGET_DEVICE=empty uv pip install --python .venv-legacy/bin/python "
        "-r runs/vllm-0.22.1/requirements.lock"
    )

    assert record_legacy_run.VLLM_COMMIT == COMMIT
    assert record_legacy_run.VLLM_TAG == TAG
    assert record_legacy_run.VLLM_REPO == REPO_URL
    assert record_legacy_run.LOCK_REL == "runs/vllm-0.22.1/requirements.lock"
    assert record_legacy_run.VLLM_REQUIREMENT == CANONICAL_VLLM
    assert lock_install in commands
    assert all("-e " not in command for command in commands)
    assert all("--editable" not in command for command in commands)
    assert all("$VLLM_CHECKOUT" not in command for command in commands)
    assert all("/Users/" not in command for command in commands)
    assert commands[-1] == ".venv/bin/python scripts/record_legacy_run.py"


def test_saved_run_artifact_setup_commands_use_lock_flow() -> None:
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    setup_commands = artifact["setup_commands"]

    assert setup_commands == record_legacy_run.SETUP_COMMANDS[:-1]
    assert artifact["command"] == record_legacy_run.SETUP_COMMANDS[-1]
    assert any("requirements.lock" in command for command in setup_commands)
    assert any(
        "uv pip install --python .venv-legacy/bin/python -r runs/vllm-0.22.1/requirements.lock"
        in command
        for command in setup_commands
    )
    assert all("-e " not in command for command in setup_commands)
    assert all("$VLLM_CHECKOUT" not in command for command in setup_commands)
    assert all("/Users/" not in command for command in setup_commands)
    lock_header = lock_text().splitlines()
    assert "#   uv venv --python 3.12 .venv-legacy" in lock_header
    assert (
        "#   VLLM_TARGET_DEVICE=empty uv pip install --python .venv-legacy/bin/python "
        "-r runs/vllm-0.22.1/requirements.lock"
    ) in lock_header
    assert artifact["command"] not in setup_commands


def test_saved_run_artifact_runs_completed_with_expected_fingerprints() -> None:
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))

    assert artifact["kind"] == "probe_run"
    assert len(artifact["runs"]) == 2
    for run in artifact["runs"]:
        assert run["ok"] is True
        assert run["finish_status"] == "completed"
        fingerprint = run["fingerprint"]
        assert fingerprint["vllm_commit"] == COMMIT
        assert fingerprint["vllm_version"] == "0.22.1"
        assert fingerprint["vllm_distribution_version"] == "0.22.1+cpu"
        assert fingerprint["python"] == FINGERPRINT["python"]
        assert fingerprint["platform"] == FINGERPRINT["platform"]


def test_saved_run_artifact_trace_sha_matches_fixture() -> None:
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))

    assert artifact["trace"]["path"] == "fixtures/qwen3/read_pdf.json"
    expected_sha = hashlib.sha256(READ_PDF.read_bytes()).hexdigest()
    assert artifact["trace"]["sha256"] == expected_sha
    assert artifact["trace"]["sha256"] == hashlib.sha256(
        (REPO_ROOT / artifact["trace"]["path"]).read_bytes()
    ).hexdigest()


def test_lock_header_matches_saved_run_fingerprints() -> None:
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    lock_lines = lock_text().splitlines()

    for run in artifact["runs"]:
        fingerprint = run["fingerprint"]
        assert (
            f"# Python {fingerprint['python']} on {fingerprint['platform']}."
            in lock_lines
        )
        assert (
            f"#   distribution {fingerprint['vllm_distribution_version']} "
            f"(module __version__: {fingerprint['vllm_version']}), "
            "built with VLLM_TARGET_DEVICE=empty"
        ) in lock_lines
        assert f"#   tag {TAG} @ {fingerprint['vllm_commit']}" in lock_lines
        assert f"# Measured vLLM source: {fingerprint['vllm_repo_remote']}" in lock_lines
