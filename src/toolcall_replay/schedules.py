"""Regroup a trace's chunks without changing tokens or text, and search for a
passing/failing boundary pair.

Schedules are built from verified token pieces only. A chunk may be split only
when every token id in it has a verified text piece and the joined pieces equal
the recorded chunk text exactly. Merging adjacent recorded chunks never needs a
mapping. The final (terminal) chunk is always preserved unchanged.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .compare import (
    RESULT_SCHEMA_VERSION,
    TOOL_NAME,
    compare_inputs,
    flatten_token_stream,
    inspect_trace,
    internal_boundaries,
    trace_meta,
)
from .runner import (
    build_probe_payload,
    run_trials,
    run_worker,
)
from .trace import Chunk, Trace

VERIFIED_TOKEN_PIECES: dict[int, str] = {
    271: "\n\n",
    198: "\n",
    27: "<",
    1628: "function",
    86779: "=",
    38623: "read_pdf",
    29: ">",
    15704: "parameter",
    28: "=",
    2799: "page",
    16: "1",
    510: "</",
    248058: "<tool_call>",
    248059: "</tool_call>",
}
VERIFIED_TOKEN_PIECES_SOURCE = (
    "manually verified against fixtures/qwen3/read_pdf.json chunk text/id pairs "
    "(Qwen3 coder tag tokens); a chunk is split only when every token in it has "
    "a piece and the joined pieces equal the recorded chunk text"
)
DEFAULT_FIXED_WIDTHS = (1, 2, 3, 4, 5, 8, 13, 64)
TAG_END_SEQUENCE = ("</parameter>", "</function>", "</tool_call>")


@dataclass
class Alignment:
    pieces: dict[int, str]
    checks: list[dict[str, Any]]
    splittable_chunks: dict[int, list[str]]
    opaque_chunks: list[int]
    terminal_chunk: int | None
    nonterminal_tokens_mapped: bool
    verified: bool
    errors: list[str]
    source: str = VERIFIED_TOKEN_PIECES_SOURCE

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "verified": self.verified,
            "errors": list(self.errors),
            "piece_count": len(self.pieces),
            "splittable_chunks": {
                str(index): len(pieces)
                for index, pieces in self.splittable_chunks.items()
            },
            "opaque_chunks": list(self.opaque_chunks),
            "terminal_chunk": self.terminal_chunk,
            "nonterminal_tokens_mapped": self.nonterminal_tokens_mapped,
            "checks": list(self.checks),
        }


def verify_alignment(
    trace: Trace, pieces: Mapping[int, str] | None = None
) -> Alignment:
    """Verify token-piece alignment against the trace's recorded chunk text."""

    resolved = dict(VERIFIED_TOKEN_PIECES if pieces is None else pieces)
    chunks = trace.chunks
    terminal_chunk = len(chunks) - 1 if chunks else None
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    splittable: dict[int, list[str]] = {}
    opaque: list[int] = []
    nonterminal_mapped = True

    for index, chunk in enumerate(chunks):
        mapped = all(token_id in resolved for token_id in chunk.ids)
        if mapped:
            joined = "".join(resolved[token_id] for token_id in chunk.ids)
            matches = joined == chunk.text
            checks.append(
                {
                    "chunk": index,
                    "mapped": True,
                    "tokens": len(chunk.ids),
                    "joined_matches_text": matches,
                    "terminal": index == terminal_chunk,
                }
            )
            if not matches:
                errors.append(
                    f"chunk {index}: joined pieces {joined!r} != recorded text "
                    f"{chunk.text!r}"
                )
            elif (
                index != terminal_chunk
                and len(chunk.ids) >= 2
                and chunk.text != ""
            ):
                splittable[index] = [resolved[tid] for tid in chunk.ids]
        else:
            checks.append(
                {
                    "chunk": index,
                    "mapped": False,
                    "tokens": len(chunk.ids),
                    "terminal": index == terminal_chunk,
                }
            )
            opaque.append(index)
            if index != terminal_chunk:
                nonterminal_mapped = False

    return Alignment(
        pieces=resolved,
        checks=checks,
        splittable_chunks=splittable,
        opaque_chunks=opaque,
        terminal_chunk=terminal_chunk,
        nonterminal_tokens_mapped=nonterminal_mapped and not errors,
        verified=not errors,
        errors=errors,
    )


@dataclass
class Schedule:
    schedule_id: str
    kind: str
    label: str
    trace: Trace
    boundaries: list[int]
    changed_offsets: list[int]
    added_offsets: list[int]
    removed_offsets: list[int]
    seed: int | None = None
    width: int | None = None

    @property
    def chunks(self) -> list[Chunk]:
        return self.trace.chunks

    @property
    def distance(self) -> int:
        return len(self.changed_offsets)

    def to_dict(self, *, include_chunks: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schedule_id": self.schedule_id,
            "kind": self.kind,
            "label": self.label,
            "steps": len(self.trace.chunks),
            "boundaries": list(self.boundaries),
            "changed_offsets": list(self.changed_offsets),
            "added_offsets": list(self.added_offsets),
            "removed_offsets": list(self.removed_offsets),
            "distance": self.distance,
        }
        if self.seed is not None:
            data["seed"] = self.seed
        if self.width is not None:
            data["width"] = self.width
        if include_chunks:
            data["chunks"] = [
                chunk.model_dump(mode="json") for chunk in self.trace.chunks
            ]
        return data


class ScheduleInvariantError(ValueError):
    """A generated grouping changed tokens, text, request or terminal state."""


def _make_schedule(
    base: Trace,
    schedule_id: str,
    kind: str,
    label: str,
    chunks: list[Chunk],
    *,
    seed: int | None = None,
    width: int | None = None,
) -> Schedule:
    if not chunks:
        raise ScheduleInvariantError(f"{schedule_id}: schedule has no chunks")
    trace = base.model_copy(update={"chunks": chunks})
    base_last = base.chunks[-1] if base.chunks else None
    new_last = trace.chunks[-1]
    if base_last is not None:
        if (
            new_last.text != base_last.text
            or new_last.ids != base_last.ids
            or new_last.finished != base_last.finished
        ):
            raise ScheduleInvariantError(
                f"{schedule_id}: terminal chunk changed; terminal events must be preserved"
            )
    comparison = compare_inputs(base, trace)
    if not comparison["identical"]:
        raise ScheduleInvariantError(
            f"{schedule_id}: grouping changed inputs: {comparison['differences']}"
        )
    base_boundaries = internal_boundaries(base)
    boundaries = internal_boundaries(trace)
    changed = sorted(set(base_boundaries) ^ set(boundaries))
    return Schedule(
        schedule_id=schedule_id,
        kind=kind,
        label=label,
        trace=trace,
        boundaries=boundaries,
        changed_offsets=changed,
        added_offsets=sorted(set(boundaries) - set(base_boundaries)),
        removed_offsets=sorted(set(base_boundaries) - set(boundaries)),
        seed=seed,
        width=width,
    )


def recorded_schedule(trace: Trace) -> Schedule:
    return _make_schedule(
        trace,
        "recorded",
        "recorded",
        "recorded chunk boundaries",
        [chunk.model_copy() for chunk in trace.chunks],
    )


def _split_chunk_chunks(
    base: Trace, alignment: Alignment, chunk_index: int, token_offset_in_chunk: int
) -> list[Chunk]:
    chunk = base.chunks[chunk_index]
    pieces = alignment.splittable_chunks[chunk_index]
    left_text = "".join(pieces[:token_offset_in_chunk])
    right_text = "".join(pieces[token_offset_in_chunk:])
    left = Chunk(text=left_text, ids=list(chunk.ids[:token_offset_in_chunk]))
    right = Chunk(text=right_text, ids=list(chunk.ids[token_offset_in_chunk:]))
    chunks: list[Chunk] = []
    for index, existing in enumerate(base.chunks):
        if index == chunk_index:
            chunks.extend([left, right])
        else:
            chunks.append(existing.model_copy())
    return chunks


def _merge_boundaries_chunks(base: Trace, removed_offsets: set[int]) -> list[Chunk]:
    chunks: list[Chunk] = []
    buffer_text = ""
    buffer_ids: list[int] = []
    total = 0
    nonterminal = base.chunks[:-1] if base.chunks else []
    for chunk in nonterminal:
        buffer_text += chunk.text
        buffer_ids.extend(chunk.ids)
        total += len(chunk.ids)
        if total not in removed_offsets:
            chunks.append(Chunk(text=buffer_text, ids=buffer_ids))
            buffer_text = ""
            buffer_ids = []
    if buffer_text or buffer_ids:
        chunks.append(Chunk(text=buffer_text, ids=buffer_ids))
    if base.chunks:
        chunks.append(base.chunks[-1].model_copy())
    return chunks


def _nonterminal_tokens(trace: Trace, pieces: Mapping[int, str]) -> list[tuple[int, str]]:
    tokens: list[tuple[int, str]] = []
    nonterminal = trace.chunks[:-1] if trace.chunks else []
    for chunk in nonterminal:
        for token_id in chunk.ids:
            if token_id not in pieces:
                raise ScheduleInvariantError(
                    f"token {token_id} has no verified text piece"
                )
            tokens.append((token_id, pieces[token_id]))
    return tokens


def _chunks_from_cuts(
    tokens: list[tuple[int, str]], cuts: Sequence[int], terminal: Chunk | None
) -> list[Chunk]:
    chunks: list[Chunk] = []
    previous = 0
    for cut in list(cuts) + [len(tokens)]:
        part = tokens[previous:cut]
        chunks.append(
            Chunk(
                text="".join(piece for _, piece in part),
                ids=[token_id for token_id, _ in part],
            )
        )
        previous = cut
    if terminal is not None:
        chunks.append(terminal.model_copy())
    return chunks


def _tag_end_offsets(
    trace: Trace, pieces: Mapping[int, str]
) -> dict[int, list[str]]:
    nonterminal = trace.chunks[:-1] if trace.chunks else []
    if not nonterminal or not all(
        all(token_id in pieces for token_id in chunk.ids) for chunk in nonterminal
    ):
        return {}
    tokens = _nonterminal_tokens(trace, pieces)
    if not tokens:
        return {}
    full_text = "".join(piece for _, piece in tokens)
    token_ends: dict[int, int] = {}
    position = 0
    for token_offset, (_, piece) in enumerate(tokens, start=1):
        position += len(piece)
        token_ends[position] = token_offset
    ends: dict[int, list[str]] = {}
    for tag in TAG_END_SEQUENCE:
        start = 0
        while True:
            found = full_text.find(tag, start)
            if found == -1:
                break
            end = found + len(tag)
            if end in token_ends:
                ends.setdefault(token_ends[end], []).append(tag)
            start = found + 1
    return ends


def generate_schedules(
    trace: Trace,
    *,
    seed: int = 0,
    fixed_widths: Sequence[int] = DEFAULT_FIXED_WIDTHS,
    irregular_count: int = 16,
    pieces: Mapping[int, str] | None = None,
    limit: int | None = None,
) -> list[Schedule]:
    """Generate verified regroupings, ordered from closest to the recording.

    The recorded schedule is always first. When ``limit`` is given the list is
    truncated to that many schedules (including the recorded one).
    """

    alignment = verify_alignment(trace, pieces)
    resolved = alignment.pieces
    schedules: list[Schedule] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def add(schedule: Schedule) -> bool:
        key = tuple(
            (chunk.text, tuple(chunk.ids), chunk.finished)
            for chunk in schedule.chunks
        )
        if key in seen_keys:
            return False
        seen_keys.add(key)
        schedules.append(schedule)
        return True

    base = recorded_schedule(trace)
    add(base)
    nonterminal = trace.chunks[:-1] if trace.chunks else []
    full_mapping = alignment.nonterminal_tokens_mapped
    tokens = _nonterminal_tokens(trace, resolved) if full_mapping else []
    total_tokens = len(tokens)
    recorded_cuts = list(base.boundaries[:-1]) if base.boundaries else []
    terminal = trace.chunks[-1] if trace.chunks else None

    def limited() -> bool:
        return limit is not None and len(schedules) >= limit

    # 1. Tag-boundary splits: adjacent legal token boundaries near the end of
    #    closing tags (first experiment: separate </parameter> from </function>).
    tag_offsets: dict[int, list[str]] = {}
    if full_mapping and alignment.splittable_chunks:
        tag_offsets = _tag_end_offsets(trace, resolved)
    if tag_offsets:
        offset_to_chunk: dict[int, int] = {}
        for index, chunk in enumerate(nonterminal):
            start = sum(len(c.ids) for c in nonterminal[:index])
            if index in alignment.splittable_chunks:
                for k in range(1, len(chunk.ids)):
                    offset_to_chunk[start + k] = index
        ordered_candidates: list[tuple[int, str]] = []
        for end in sorted(tag_offsets):
            for tag in tag_offsets[end]:
                for distance, offset in (
                    (0, end),
                    (-1, end - 1),
                    (1, end + 1),
                    (-2, end - 2),
                    (2, end + 2),
                ):
                    if offset in offset_to_chunk and offset not in recorded_cuts:
                        ordered_candidates.append((offset, tag))
        tag_seen: set[int] = set()
        for offset, tag in ordered_candidates:
            if limited():
                break
            if offset in tag_seen:
                continue
            tag_seen.add(offset)
            chunk_index = offset_to_chunk[offset]
            chunk_start = sum(len(c.ids) for c in nonterminal[:chunk_index])
            chunks = _split_chunk_chunks(
                trace, alignment, chunk_index, offset - chunk_start
            )
            add(
                _make_schedule(
                    trace,
                    f"tag-{offset}",
                    "tag_boundary",
                    f"split at token offset {offset} near {tag}",
                    chunks,
                )
            )

    # 2. Every other single legal split boundary (verified chunks only).
    if not limited():
        for chunk_index in sorted(alignment.splittable_chunks):
            if limited():
                break
            chunk_start = sum(len(c.ids) for c in nonterminal[:chunk_index])
            for k in range(1, len(trace.chunks[chunk_index].ids)):
                if limited():
                    break
                offset = chunk_start + k
                if offset in recorded_cuts:
                    continue
                chunks = _split_chunk_chunks(trace, alignment, chunk_index, k)
                add(
                    _make_schedule(
                        trace,
                        f"split-{offset}",
                        "split",
                        f"split at token offset {offset}",
                        chunks,
                    )
                )

    # 3. Merges: remove non-empty subsets of recorded non-terminal boundaries.
    if recorded_cuts and not limited():
        for remove_count in range(1, len(recorded_cuts) + 1):
            if limited():
                break
            for removed in itertools.combinations(recorded_cuts, remove_count):
                if limited():
                    break
                removed_set = set(removed)
                chunks = _merge_boundaries_chunks(trace, removed_set)
                label = "merge removing boundaries " + ", ".join(
                    str(value) for value in removed
                )
                add(
                    _make_schedule(
                        trace,
                        "merge-" + "-".join(str(v) for v in removed),
                        "merge",
                        label,
                        chunks,
                    )
                )

    # 4. Fixed-width token groupings (all non-terminal tokens must be mapped).
    if full_mapping and total_tokens >= 2 and not limited():
        for width in sorted(set(int(w) for w in fixed_widths)):
            if limited():
                break
            if width <= 0:
                continue
            cuts = list(range(width, total_tokens, width))
            chunks = _chunks_from_cuts(tokens, cuts, terminal)
            add(
                _make_schedule(
                    trace,
                    f"width-{width}",
                    "fixed_width",
                    f"fixed width {width} token(s)",
                    chunks,
                    width=width,
                )
            )

    # 5. Seeded irregular groupings.
    if full_mapping and total_tokens >= 2 and irregular_count > 0 and not limited():
        rng = random.Random(seed)
        added = 0
        attempts = 0
        max_cuts = max(1, min(total_tokens - 1, 8))
        while added < irregular_count and attempts < irregular_count * 20 and not limited():
            attempts += 1
            cut_count = rng.randint(1, max_cuts)
            cuts = sorted(rng.sample(range(1, total_tokens), cut_count))
            chunks = _chunks_from_cuts(tokens, cuts, terminal)
            schedule = _make_schedule(
                trace,
                f"irregular-{added + 1}",
                "irregular",
                f"irregular grouping {added + 1} (seed {seed})",
                chunks,
                seed=seed,
            )
            if add(schedule):
                added += 1

    if limit is not None:
        schedules = schedules[: max(0, limit)]
    return schedules


def _trial_signature(record: Mapping[str, Any]) -> tuple[Any, ...]:
    calls = record.get("calls") or []
    return (
        record.get("outcome"),
        record.get("status"),
        tuple(record.get("findings") or []),
        tuple((call.get("name"), call.get("arguments")) for call in calls),
    )


def _call_arguments(record: Mapping[str, Any]) -> str | None:
    calls = record.get("calls") or []
    if not calls:
        return None
    return calls[0].get("arguments")


def _trial_record(
    schedule: Schedule,
    trial: Mapping[str, Any] | None,
    *,
    baseline_codes: list[str] | None,
) -> dict[str, Any]:
    trial = trial or {}
    ok = trial.get("ok") is True
    events = trial.get("events") if isinstance(trial.get("events"), list) else []
    base_fields: dict[str, Any] = {
        "schedule_id": schedule.schedule_id,
        "kind": schedule.kind,
        "label": schedule.label,
        "seed": schedule.seed,
        "width": schedule.width,
        "steps": len(schedule.chunks),
        "boundaries": list(schedule.boundaries),
        "changed_offsets": list(schedule.changed_offsets),
        "added_offsets": list(schedule.added_offsets),
        "removed_offsets": list(schedule.removed_offsets),
        "distance": schedule.distance,
        "chunks": [
            chunk.model_dump(mode="json") for chunk in schedule.chunks
        ],
        "events": events,
        "finish_status": trial.get("finish_status"),
    }
    if not ok:
        error = trial.get("error")
        if not isinstance(error, dict):
            error = {
                "type": "WorkerError",
                "message": "trial returned ok=false without error details",
            }
        base_fields.update(
            {
                "outcome": "error",
                "status": "error",
                "exit_code": 2,
                "findings": [str(error.get("type", "PARSER_EXCEPTION"))],
                "calls": [],
                "checks": {},
                "result": None,
                "error": error,
            }
        )
        return base_fields

    result = inspect_trace(
        schedule.trace,
        events=events,
        evidence="replayed",
        finish_status=trial.get("finish_status"),
    )
    codes = [finding["code"] for finding in result["findings"]]
    if result["status"] == "pass":
        outcome = "pass"
    elif result["status"] == "fail" and (
        baseline_codes is None or codes == baseline_codes
    ):
        outcome = "fail"
    elif result["status"] == "fail":
        outcome = "other_failure"
    else:
        outcome = "incomplete"
    base_fields.update(
        {
            "outcome": outcome,
            "status": result["status"],
            "exit_code": result["exit_code"],
            "findings": codes,
            "calls": [
                {
                    "index": call["index"],
                    "name": call["name"],
                    "arguments": call["arguments"],
                    "json_valid": call["json"]["valid"],
                    "value": call["json"]["value"],
                    "checks": call["checks"],
                }
                for call in result["calls"]
            ],
            "checks": result["checks"],
            "result": result,
            "error": None,
        }
    )
    return base_fields


def _cache_key(
    *,
    adapter: str | Path,
    python: str | Path,
    base_payload: Mapping[str, Any],
    chunks: list[dict[str, Any]],
) -> str:
    adapter_path = Path(adapter)
    try:
        adapter_digest = hashlib.sha256(adapter_path.read_bytes()).hexdigest()
    except OSError:
        adapter_digest = str(adapter_path)
    material = {
        "adapter_sha256": adapter_digest,
        "python": str(python),
        "engine": base_payload.get("engine"),
        "tokenizer": base_payload.get("tokenizer"),
        "request": base_payload.get("request"),
        "chunks": chunks,
    }
    encoded = json.dumps(material, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _trial_request(trial_id: str, schedule: Schedule) -> dict[str, Any]:
    return {
        "trial_id": trial_id,
        "chunks": [
            chunk.model_dump(mode="json") for chunk in schedule.chunks
        ],
    }


def _strip_trial_for_cache(trial: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ok": trial.get("ok") is True,
        "events": trial.get("events") or [],
        "content_events": trial.get("content_events") or [],
        "reasoning_events": trial.get("reasoning_events") or [],
        "finish_status": trial.get("finish_status"),
        "error": trial.get("error"),
    }


def _load_cache(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    cache_file = Path(path)
    if not cache_file.exists():
        return {}
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    entries = data.get("entries") if isinstance(data, dict) else None
    return entries if isinstance(entries, dict) else {}


def _save_cache(path: str | Path | None, entries: dict[str, Any]) -> None:
    if path is None:
        return
    cache_file = Path(path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {"schema_version": 1, "entries": entries},
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )


def search_boundary_pair(
    trace: Trace,
    *,
    python: str | Path,
    adapter: str | Path,
    budget: int = 96,
    seed: int = 0,
    timeout: float = 300.0,
    fixed_widths: Sequence[int] = DEFAULT_FIXED_WIDTHS,
    irregular_count: int = 16,
    stability_runs: int = 3,
    pieces: Mapping[int, str] | None = None,
    cache_path: str | Path | None = None,
    path: str | None = None,
) -> dict[str, Any]:
    """Replay the recorded schedule, then search verified regroupings for a
    stable passing control against the reproduced failing recorded schedule."""

    if budget < 1:
        raise ValueError("budget must be at least 1")
    if stability_runs < 1:
        raise ValueError("stability_runs must be at least 1")

    alignment = verify_alignment(trace, pieces)
    base_payload = build_probe_payload(trace)
    fingerprint: dict[str, Any] | None = None
    meta = trace_meta(trace, path, complete=trace.is_complete)
    candidates = generate_schedules(
        trace,
        seed=seed,
        fixed_widths=fixed_widths,
        irregular_count=irregular_count,
        pieces=pieces,
        limit=budget,
    )
    baseline_schedule = candidates[0]
    candidates_rest = candidates[1:]

    def envelope(
        *,
        status: str,
        exit_code: int,
        error: dict[str, Any] | None,
        baseline: dict[str, Any],
        pair: dict[str, Any] | None,
        trials: list[dict[str, Any]],
        trials_run: int,
        cache_hits: int,
    ) -> dict[str, Any]:
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "tool": TOOL_NAME,
            "command": "isolate",
            "trace": meta,
            "status": status,
            "exit_code": exit_code,
            "error": error,
            "findings": [],
            "baseline": baseline,
            "pair": pair,
            "trials": trials,
            "trial_budget": budget,
            "trials_run": trials_run,
            "cache_hits": cache_hits,
            "seed": seed,
            "stability_runs": stability_runs,
            "search": {
                "trial_budget": budget,
                "seed": seed,
                "stability_runs": stability_runs,
                "fixed_widths": list(fixed_widths),
                "irregular_count": irregular_count,
            },
            "fingerprint": fingerprint,
            "alignment": alignment.to_dict(),
        }

    # 1. Replay the recorded schedule first.
    recorded_run = run_worker(
        base_payload, python=python, adapter=adapter, timeout=timeout
    )
    fingerprint = recorded_run.get("fingerprint")
    baseline_trial = {
        "trial_id": "recorded",
        "ok": recorded_run.get("ok") is True,
        "events": recorded_run.get("events") or [],
        "content_events": recorded_run.get("content_events") or [],
        "reasoning_events": recorded_run.get("reasoning_events") or [],
        "finish_status": recorded_run.get("finish_status"),
        "error": recorded_run.get("error"),
    }
    baseline_record = _trial_record(
        baseline_schedule, baseline_trial, baseline_codes=None
    )
    trials: list[dict[str, Any]] = [baseline_record]

    if baseline_record["outcome"] != "fail":
        return envelope(
            status="inconclusive",
            exit_code=2,
            error={
                "code": "ORIGINAL_NOT_REPRODUCED",
                "message": (
                    "the recorded schedule did not reproduce a failing result; "
                    f"witnessed status={baseline_record['status']!r}, "
                    f"findings={baseline_record['findings']}"
                ),
                "details": {
                    "outcome": baseline_record["outcome"],
                    "status": baseline_record["status"],
                    "findings": baseline_record["findings"],
                },
            },
            baseline=baseline_record,
            pair=None,
            trials=trials,
            trials_run=1,
            cache_hits=0,
        )

    baseline_codes = list(baseline_record["findings"])

    # 2. Evaluate candidate schedules in one worker process (fresh state per
    #    trial), consulting the optional cache by input, adapter and schedule.
    cache_entries = _load_cache(cache_path)
    pending: list[dict[str, Any]] = []
    pending_schedules: dict[str, Schedule] = {}
    resolved_trials: dict[str, dict[str, Any]] = {}
    cache_hits = 0
    touched_keys: list[str] = []
    for schedule in candidates_rest:
        request = _trial_request(schedule.schedule_id, schedule)
        key = _cache_key(
            adapter=adapter,
            python=python,
            base_payload=base_payload,
            chunks=request["chunks"],
        )
        cached = cache_entries.get(key)
        if isinstance(cached, dict) and isinstance(cached.get("trial"), dict):
            trial_data = {"trial_id": schedule.schedule_id, **cached["trial"]}
            resolved_trials[schedule.schedule_id] = trial_data
            cache_hits += 1
            continue
        pending.append(request)
        pending_schedules[schedule.schedule_id] = schedule
        touched_keys.append(key)

    if pending:
        batch = run_trials(
            base_payload, pending, python=python, adapter=adapter, timeout=timeout
        )
        if batch.get("fingerprint") is not None:
            fingerprint = batch.get("fingerprint")
        for trial in batch["trials"]:
            resolved_trials[trial["trial_id"]] = trial
        for request, key in zip(pending, touched_keys):
            trial = resolved_trials[request["trial_id"]]
            cache_entries[key] = {
                "fingerprint": batch.get("fingerprint"),
                "trial": _strip_trial_for_cache(trial),
            }
        _save_cache(cache_path, cache_entries)

    candidate_records: list[dict[str, Any]] = []
    for schedule in candidates_rest:
        trial = resolved_trials.get(schedule.schedule_id)
        record = _trial_record(
            schedule, trial, baseline_codes=baseline_codes
        )
        candidate_records.append(record)
        trials.append(record)

    trials_run = 1 + len(candidates_rest)
    passing = [
        (index, schedule, record)
        for index, (schedule, record) in enumerate(
            zip(candidates_rest, candidate_records)
        )
        if record["outcome"] == "pass"
    ]
    if not passing:
        return envelope(
            status="inconclusive",
            exit_code=2,
            error={
                "code": "INCONCLUSIVE_SEARCH",
                "message": (
                    f"no passing schedule found in {trials_run} trial(s) "
                    f"(budget {budget}, seed {seed})"
                ),
                "details": {
                    "trial_budget": budget,
                    "trials_run": trials_run,
                    "seed": seed,
                },
            },
            baseline=baseline_record,
            pair=None,
            trials=trials,
            trials_run=trials_run,
            cache_hits=cache_hits,
        )

    _, passing_schedule, passing_record = min(
        passing,
        key=lambda item: (item[1].distance, len(item[1].chunks), item[0]),
    )

    base_flat = flatten_token_stream(trace)
    pass_flat = flatten_token_stream(passing_schedule.trace)
    inputs_comparison = compare_inputs(trace, passing_schedule.trace)
    pair: dict[str, Any] = {
        "failing": baseline_record,
        "passing": passing_record,
        "distance": passing_schedule.distance,
        "changed_offsets": list(passing_schedule.changed_offsets),
        "added_offsets": list(passing_schedule.added_offsets),
        "removed_offsets": list(passing_schedule.removed_offsets),
        "identical_inputs": inputs_comparison["identical"],
        "identical_text": base_flat["text"] == pass_flat["text"],
        "identical_token_ids": base_flat["ids"] == pass_flat["ids"],
        "identical_request": base_flat["request"] == pass_flat["request"],
        "failing_arguments": _call_arguments(baseline_record),
        "passing_arguments": _call_arguments(passing_record),
        "failing_findings": list(baseline_record["findings"]),
        "passing_findings": list(passing_record["findings"]),
        "stable": False,
        "stability": {"runs": stability_runs, "observations": []},
    }

    # 3. Re-run the pair in fresh worker processes before calling it stable.
    failing_request = _trial_request("failing", baseline_schedule)
    passing_request = _trial_request("passing", passing_schedule)
    observations: list[dict[str, Any]] = []
    stable = True
    for run_index in range(1, stability_runs + 1):
        repeat = run_trials(
            base_payload,
            [failing_request, passing_request],
            python=python,
            adapter=adapter,
            timeout=timeout,
        )
        repeat_by_id = {trial["trial_id"]: trial for trial in repeat["trials"]}
        repeat_failing = _trial_record(
            baseline_schedule, repeat_by_id.get("failing"), baseline_codes=None
        )
        repeat_passing = _trial_record(
            passing_schedule, repeat_by_id.get("passing"), baseline_codes=baseline_codes
        )
        failing_matches = _trial_signature(repeat_failing) == _trial_signature(
            baseline_record
        )
        passing_matches = _trial_signature(repeat_passing) == _trial_signature(
            passing_record
        )
        if not (failing_matches and passing_matches):
            stable = False
        observations.append(
            {
                "run": run_index,
                "failing_matches": failing_matches,
                "passing_matches": passing_matches,
                "failing_arguments": _call_arguments(repeat_failing),
                "passing_arguments": _call_arguments(repeat_passing),
                "failing_findings": repeat_failing["findings"],
                "passing_findings": repeat_passing["findings"],
            }
        )
    pair["stable"] = stable
    pair["stability"] = {"runs": stability_runs, "observations": observations}

    if not stable:
        return envelope(
            status="inconclusive",
            exit_code=2,
            error={
                "code": "UNSTABLE_PAIR",
                "message": (
                    "the passing/failing pair did not reproduce identically in "
                    f"all {stability_runs} fresh-state stability runs"
                ),
                "details": {"runs": stability_runs},
            },
            baseline=baseline_record,
            pair=pair,
            trials=trials,
            trials_run=trials_run,
            cache_hits=cache_hits,
        )

    return envelope(
        status="found",
        exit_code=0,
        error=None,
        baseline=baseline_record,
        pair=pair,
        trials=trials,
        trials_run=trials_run,
        cache_hits=cache_hits,
    )
