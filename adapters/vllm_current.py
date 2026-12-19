#!/usr/bin/env python3
"""Worker for the unified vLLM parser interface (ParserManager / parse_delta).

Run only with a Python environment that has the pinned current vLLM checkout
installed, for example:

    .venv-current/bin/python adapters/vllm_current.py < input.json

Reads input-only JSON on stdin (same envelope as ``vllm_legacy.py``) and writes
exactly one JSON result to stdout. Library logging and stray prints go to
stderr so stdout stays a pure protocol channel. Expected and observed outputs
never reach this process; the parent compares them.
"""

from __future__ import annotations

import json
import logging
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ADAPTER_NAME = "vllm_current"
INTERFACE = "parse_delta"
IMPORT_COMMAND = (
    "from vllm.parser.parser_manager import ParserManager; "
    "ParserManager.get_parser(tool_parser_name='qwen3_coder', "
    "enable_auto_tools=True, tokenizer=tokenizer)"
)
PARSER_NAME = "qwen3_coder"


class _StubTokenizer:
    """Minimal tokenizer stub mirroring vLLM's parser-engine test tokenizer."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = dict(vocab)
        self._id_to_text = {token_id: text for text, token_id in vocab.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, token_ids: list[int]) -> str:
        return "".join(
            self._id_to_text.get(
                token_id, chr(token_id) if token_id < 128 else f"<{token_id}>"
            )
            for token_id in token_ids
        )

    def encode(self, text: str) -> list[int]:
        return [1, 2, 3]

    @property
    def all_special_tokens(self) -> list[str]:
        return list(self._vocab)

    @property
    def all_special_ids(self) -> list[int]:
        return list(self._vocab.values())


def _git(repo_root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _public_remote(remote: str | None) -> str | None:
    if remote and remote.startswith(("https://", "http://", "git@", "ssh://")):
        return remote
    return None


def _distribution_version() -> str | None:
    try:
        from importlib.metadata import version as dist_version

        return dist_version("vllm")
    except Exception:
        return None


def _direct_url_vcs() -> tuple[str | None, str | None]:
    """Read PEP 610 direct_url.json for non-editable VCS installs (e.g. from the lock)."""

    try:
        from importlib.metadata import distribution

        raw = distribution("vllm").read_text("direct_url.json")
        data = json.loads(raw) if raw else None
    except Exception:
        return None, None
    if not isinstance(data, dict):
        return None, None
    url = data.get("url") if isinstance(data.get("url"), str) else None
    commit: str | None = None
    vcs_info = data.get("vcs_info")
    if isinstance(vcs_info, dict) and isinstance(vcs_info.get("commit_id"), str):
        commit = vcs_info["commit_id"]
    if url and url.startswith("git+"):
        url = url[len("git+") :]
    if url and commit is None and "@" in url:
        base, _, revision = url.rpartition("@")
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            url, commit = base, revision
    remote = url if url and url.endswith(".git") else None
    return commit, remote


def _fingerprint(parser_cls: type | None, vllm_module: Any) -> dict[str, Any]:
    package_file = Path(vllm_module.__file__).resolve()
    repo_root = package_file.parent.parent
    git_commit = _git(repo_root, "rev-parse", "HEAD")
    tracked_changes = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
    git_remote = _git(repo_root, "config", "--get", "remote.origin.url")
    direct_commit, direct_remote = _direct_url_vcs()
    commit = git_commit or direct_commit
    remote = git_remote or direct_remote
    module_version = getattr(vllm_module, "__version__", None)
    distribution_version = _distribution_version()
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "vllm_version": module_version or distribution_version,
        "vllm_distribution_version": distribution_version,
        "vllm_commit": commit,
        "vllm_worktree_dirty": (
            bool(tracked_changes) if tracked_changes is not None else None
        ),
        "vllm_worktree_dirty_scope": "tracked files only",
        "vllm_repo_remote": _public_remote(remote),
        "vllm_package_dir": "vllm",
        "parser_class": (
            f"{parser_cls.__module__}.{parser_cls.__qualname__}"
            if parser_cls is not None
            else None
        ),
        "import_command": IMPORT_COMMAND,
        "adapter": ADAPTER_NAME,
        "adapter_interface": f"Parser.{INTERFACE}",
    }


def _emit_tool_call_event(
    step: int, tool_call: Any, events: list[dict[str, Any]]
) -> None:
    function = getattr(tool_call, "function", None)
    event: dict[str, Any] = {"step": step, "index": int(tool_call.index)}
    call_id = getattr(tool_call, "id", None)
    if call_id is not None:
        event["id"] = call_id
    if function is not None:
        name = getattr(function, "name", None)
        if name is not None:
            event["name"] = name
        arguments = getattr(function, "arguments", None)
        if arguments is not None:
            event["arguments"] = arguments
    events.append(event)


def _failure(base: dict[str, Any], exc: Exception, stage: str, *, step: int | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {
        "type": type(exc).__name__,
        "message": str(exc),
        "stage": stage,
    }
    if step is not None:
        error["step"] = step
    base.update({"ok": False, "finish_status": "error", "error": error})
    return base


def run(payload: dict[str, Any]) -> dict[str, Any]:
    import vllm
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.parser.parser_manager import ParserManager

    parser_name = (payload.get("engine") or {}).get("parser", PARSER_NAME)
    base: dict[str, Any] = {
        "ok": True,
        "adapter": ADAPTER_NAME,
        "interface": INTERFACE,
        "parser": parser_name,
        "fingerprint": None,
        "events": [],
        "content_events": [],
        "reasoning_events": [],
        "finish_status": "incomplete",
        "error": None,
    }
    if parser_name != PARSER_NAME:
        return _failure(
            base,
            ValueError(
                f"{ADAPTER_NAME} only supports parser {PARSER_NAME!r}, "
                f"got {parser_name!r}"
            ),
            "setup",
        )

    chunks = payload.get("chunks") or []
    tokenizer = _StubTokenizer((payload.get("tokenizer") or {}).get("vocab") or {})
    try:
        request = ChatCompletionRequest.model_validate(payload["request"])
        parser_cls = ParserManager.get_parser(
            tool_parser_name=parser_name,
            enable_auto_tools=True,
            tokenizer=tokenizer,
        )
        if parser_cls is None:
            raise RuntimeError(
                "ParserManager.get_parser returned None for qwen3_coder"
            )
        parser = parser_cls(
            tokenizer,
            tools=request.tools,
            chat_template_kwargs={"enable_thinking": False},
        )
    except Exception as exc:
        return _failure(base, exc, "setup")
    base["fingerprint"] = _fingerprint(parser_cls, vllm)

    events: list[dict[str, Any]] = base["events"]
    content_events: list[dict[str, Any]] = base["content_events"]
    reasoning_events: list[dict[str, Any]] = base["reasoning_events"]

    for step, chunk in enumerate(chunks, start=1):
        delta_text = chunk["text"]
        delta_ids = list(chunk["ids"])
        finished = chunk.get("finished") is True
        try:
            output = parser.parse_delta(
                delta_text,
                delta_ids,
                request,
                prompt_token_ids=[],
                finished=finished,
            )
        except Exception as exc:
            return _failure(base, exc, INTERFACE, step=step)
        if output is None:
            continue
        content = getattr(output, "content", None)
        if content is not None:
            content_events.append({"step": step, "text": content})
        reasoning = getattr(output, "reasoning", None)
        if reasoning is not None:
            reasoning_events.append({"step": step, "text": reasoning})
        for tool_call in getattr(output, "tool_calls", None) or []:
            _emit_tool_call_event(step, tool_call, events)

    if chunks and chunks[-1].get("finished") is True:
        base["finish_status"] = "completed"
    return base


def _run_batch_trial(
    trial: dict[str, Any],
    *,
    request_data: dict[str, Any],
    tokenizer: _StubTokenizer,
    parser_cls: type,
    request_cls: Any,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "trial_id": trial.get("trial_id"),
        "ok": True,
        "events": [],
        "content_events": [],
        "reasoning_events": [],
        "finish_status": "incomplete",
        "error": None,
    }
    chunks = trial.get("chunks") or []
    try:
        request = request_cls.model_validate(request_data)
        parser = parser_cls(
            tokenizer,
            tools=request.tools,
            chat_template_kwargs={"enable_thinking": False},
        )
    except Exception as exc:
        result.update(
            {
                "ok": False,
                "finish_status": "error",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "stage": "setup",
                },
            }
        )
        return result

    for step, chunk in enumerate(chunks, start=1):
        delta_text = chunk["text"]
        delta_ids = list(chunk["ids"])
        finished = chunk.get("finished") is True
        try:
            output = parser.parse_delta(
                delta_text,
                delta_ids,
                request,
                prompt_token_ids=[],
                finished=finished,
            )
        except Exception as exc:
            result.update(
                {
                    "ok": False,
                    "finish_status": "error",
                    "error": {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "stage": INTERFACE,
                        "step": step,
                    },
                }
            )
            return result
        if output is None:
            continue
        content = getattr(output, "content", None)
        if content is not None:
            result["content_events"].append({"step": step, "text": content})
        reasoning = getattr(output, "reasoning", None)
        if reasoning is not None:
            result["reasoning_events"].append({"step": step, "text": reasoning})
        for tool_call in getattr(output, "tool_calls", None) or []:
            _emit_tool_call_event(step, tool_call, result["events"])
    if chunks and chunks[-1].get("finished") is True:
        result["finish_status"] = "completed"
    return result


def run_batch(payload: dict[str, Any]) -> dict[str, Any]:
    import vllm
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.parser.parser_manager import ParserManager

    parser_name = (payload.get("engine") or {}).get("parser", PARSER_NAME)
    base: dict[str, Any] = {
        "ok": True,
        "adapter": ADAPTER_NAME,
        "interface": INTERFACE,
        "parser": parser_name,
        "fingerprint": None,
        "trials": [],
        "error": None,
    }
    if parser_name != PARSER_NAME:
        base.update(
            {
                "ok": False,
                "error": {
                    "type": "UnsupportedParser",
                    "message": (
                        f"{ADAPTER_NAME} only supports parser {PARSER_NAME!r}, "
                        f"got {parser_name!r}"
                    ),
                    "stage": "setup",
                },
            }
        )
        return base
    tokenizer = _StubTokenizer((payload.get("tokenizer") or {}).get("vocab") or {})
    parser_cls = ParserManager.get_parser(
        tool_parser_name=parser_name,
        enable_auto_tools=True,
        tokenizer=tokenizer,
    )
    if parser_cls is None:
        base.update(
            {
                "ok": False,
                "error": {
                    "type": "RuntimeError",
                    "message": "ParserManager.get_parser returned None for qwen3_coder",
                    "stage": "setup",
                },
            }
        )
        return base
    base["fingerprint"] = _fingerprint(parser_cls, vllm)
    request_data = payload["request"]
    for trial in payload.get("trials") or []:
        base["trials"].append(
            _run_batch_trial(
                trial,
                request_data=request_data,
                tokenizer=tokenizer,
                parser_cls=parser_cls,
                request_cls=ChatCompletionRequest,
            )
        )
    return base


def main() -> int:
    real_stdout = sys.stdout
    sys.stdout = sys.stderr  # keep stdout protocol-pure even if a library prints
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)

    def emit(result: dict[str, Any], code: int = 0) -> int:
        real_stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        real_stdout.flush()
        return code

    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return emit(
            {
                "ok": False,
                "adapter": ADAPTER_NAME,
                "interface": INTERFACE,
                "parser": None,
                "fingerprint": None,
                "events": [],
                "content_events": [],
                "finish_status": "error",
                "error": {
                    "type": "InvalidInput",
                    "message": f"stdin is not valid JSON: {exc.msg}",
                    "stage": "input",
                },
            },
            code=2,
        )
    if not isinstance(payload, dict):
        return emit(
            {
                "ok": False,
                "adapter": ADAPTER_NAME,
                "interface": INTERFACE,
                "parser": None,
                "fingerprint": None,
                "events": [],
                "content_events": [],
                "finish_status": "error",
                "error": {
                    "type": "InvalidInput",
                    "message": "stdin JSON must be an object",
                    "stage": "input",
                },
            },
            code=2,
        )
    try:
        if isinstance(payload.get("trials"), list):
            return emit(run_batch(payload))
        return emit(run(payload))
    except Exception as exc:
        import traceback

        traceback.print_exc(file=sys.stderr)
        return emit(
            {
                "ok": False,
                "adapter": ADAPTER_NAME,
                "interface": INTERFACE,
                "parser": (payload.get("engine") or {}).get("parser"),
                "fingerprint": None,
                "events": [],
                "content_events": [],
                "finish_status": "error",
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "stage": "worker",
                },
            }
        )


if __name__ == "__main__":
    raise SystemExit(main())
