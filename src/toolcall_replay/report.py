"""Build one self-contained interactive HTML viewer from saved results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .compare import RESULT_SCHEMA_VERSION, TOOL_NAME
from .runner import normalize_events

VIEWER_ARTIFACTS = ("test_repro.py", "report.md", "fixture.json", "requirements.lock")


class ViewerError(Exception):
    def __init__(
        self, code: str, message: str, details: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            out["details"] = self.details
        return out


def _call_summary(call: Mapping[str, Any]) -> dict[str, Any]:
    json_info = call.get("json") if isinstance(call.get("json"), Mapping) else {}
    return {
        "index": call.get("index"),
        "name": call.get("name"),
        "arguments": call.get("arguments"),
        "json_valid": (
            json_info.get("valid")
            if "valid" in json_info
            else call.get("json_valid")
        ),
        "value": (
            json_info.get("value") if "valid" in json_info else call.get("value")
        ),
        "checks": call.get("checks") or {},
    }


def _fingerprint_revision(
    name: str, fingerprint: Mapping[str, Any] | None
) -> str | None:
    if not isinstance(fingerprint, Mapping):
        return None
    commit = fingerprint.get("vllm_commit")
    short_commit = commit[:12] if isinstance(commit, str) else "unknown"
    return (
        f"{name}: vllm {fingerprint.get('vllm_version')} @ {short_commit} "
        f"({fingerprint.get('adapter')})"
    )


def _viewer_run_from_trial(trial: Mapping[str, Any]) -> dict[str, Any]:
    checks = trial.get("checks") or {}
    events = trial.get("events") if isinstance(trial.get("events"), list) else []
    safe_events = [event for event in events if isinstance(event, Mapping)]
    return {
        "id": trial.get("schedule_id"),
        "label": trial.get("label"),
        "kind": trial.get("kind"),
        "outcome": trial.get("outcome"),
        "status": trial.get("status"),
        "findings": list(trial.get("findings") or []),
        "json_verdict": (checks.get("json") or {}).get("status"),
        "schema_verdict": (checks.get("schema") or {}).get("status"),
        "steps": len(trial.get("chunks") or []),
        "chunks": list(trial.get("chunks") or []),
        "events": normalize_events(safe_events),
        "calls": [
            _call_summary(call) for call in (trial.get("calls") or [])
        ],
        "boundaries": list(trial.get("boundaries") or []),
        "changed_offsets": list(trial.get("changed_offsets") or []),
        "added_offsets": list(trial.get("added_offsets") or []),
        "removed_offsets": list(trial.get("removed_offsets") or []),
        "distance": trial.get("distance"),
        "finish_status": trial.get("finish_status"),
        "source": "trial",
    }


def _compare_run(
    side_key: str,
    side: Mapping[str, Any],
    *,
    baseline_chunks: list[dict[str, Any]],
    baseline_boundaries: list[int],
) -> dict[str, Any]:
    result = side.get("result") or {}
    replay = side.get("replay") or {}
    checks = result.get("checks") or {}
    events = replay.get("events") if isinstance(replay.get("events"), list) else []
    safe_events = [event for event in events if isinstance(event, Mapping)]
    status = result.get("status")
    outcome = "pass" if status == "pass" else "fail" if status == "fail" else status
    return {
        "id": f"build-{side_key}",
        "label": f"{side.get('name', side_key)} — original schedule (different build)",
        "kind": "build_comparison",
        "outcome": outcome,
        "status": status,
        "findings": [
            finding.get("code") for finding in (result.get("findings") or [])
        ],
        "json_verdict": (checks.get("json") or {}).get("status"),
        "schema_verdict": (checks.get("schema") or {}).get("status"),
        "steps": len(baseline_chunks),
        "chunks": baseline_chunks,
        "events": normalize_events(safe_events),
        "calls": [
            _call_summary(call) for call in (result.get("calls") or [])
        ],
        "boundaries": list(baseline_boundaries),
        "changed_offsets": [],
        "added_offsets": [],
        "removed_offsets": [],
        "distance": 0,
        "finish_status": replay.get("finish_status"),
        "source": "compare",
    }


def _replay_commands(
    compare: Mapping[str, Any] | None, trace_display: str
) -> list[str]:
    commands: list[str] = []
    if isinstance(compare, Mapping):
        for side_key in ("left", "right"):
            side = compare.get(side_key)
            if not isinstance(side, Mapping):
                continue
            replay = side.get("replay") or {}
            invocation = replay.get("invocation") or {}
            python = invocation.get("python")
            adapter = invocation.get("adapter")
            if python and adapter:
                commands.append(
                    f"toolcall-replay replay {trace_display} "
                    f"--python {Path(str(python)).as_posix()} "
                    f"--adapter {Path(str(adapter)).as_posix()}"
                )
    if not commands:
        commands.append(
            f"toolcall-replay replay {trace_display} --python <python> --adapter <adapter>"
        )
    return commands


def build_viewer_data(
    isolate: Mapping[str, Any],
    *,
    compare: Mapping[str, Any] | None = None,
    export_dir: str | Path | None = None,
) -> dict[str, Any]:
    trials = isolate.get("trials")
    if not isinstance(trials, list) or not trials:
        raise ViewerError(
            "VISUALIZE_INPUT_INVALID",
            "isolate result has no trials to display",
        )
    runs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for trial in trials:
        if not isinstance(trial, Mapping) or not trial.get("schedule_id"):
            raise ViewerError(
                "VISUALIZE_INPUT_INVALID",
                "isolate trial is missing a schedule_id",
            )
        run = _viewer_run_from_trial(trial)
        if run["id"] in seen_ids:
            run["id"] = f"{run['id']}#{len(runs)}"
        seen_ids.add(run["id"])
        runs.append(run)

    baseline = isolate.get("baseline")
    if not isinstance(baseline, Mapping):
        baseline = trials[0]
    baseline_run = next(
        (run for run in runs if run["id"] == baseline.get("schedule_id")), runs[0]
    )
    baseline_chunks = baseline_run["chunks"]
    baseline_boundaries = baseline_run["boundaries"]
    trace = isolate.get("trace") or {}
    trace_path = trace.get("path")
    trace_display = (
        Path(str(trace_path)).name
        if trace_path and Path(str(trace_path)).is_absolute()
        else (str(trace_path) if trace_path else "<trace>")
    )

    pair = isolate.get("pair") if isinstance(isolate.get("pair"), Mapping) else None
    default_a = baseline_run["id"]
    default_b = None
    if pair:
        failing = (pair.get("failing") or {}).get("schedule_id")
        passing = (pair.get("passing") or {}).get("schedule_id")
        if failing in seen_ids:
            default_a = failing
        if passing in seen_ids:
            default_b = passing
    if default_b is None or default_b == default_a:
        default_b = next(
            (run["id"] for run in runs if run["id"] != default_a), default_a
        )

    source_revisions: list[str] = []
    compare_summary: dict[str, Any] | None = None
    if isinstance(compare, Mapping):
        for side_key in ("left", "right"):
            side = compare.get(side_key)
            if not isinstance(side, Mapping):
                continue
            replay = side.get("replay") or {}
            revision = _fingerprint_revision(
                str(side.get("name", side_key)), replay.get("fingerprint")
            )
            if revision:
                source_revisions.append(revision)
        compare_summary = {
            "verdict": compare.get("verdict"),
            "first_diff_step": (compare.get("emissions") or {}).get("first_diff_step"),
            "left_name": (compare.get("left") or {}).get("name"),
            "right_name": (compare.get("right") or {}).get("name"),
        }
        same_schedule = (
            (compare.get("left") or {}).get("trace", {}).get("path")
            == trace_path
            and (compare.get("right") or {}).get("trace", {}).get("path")
            == trace_path
            and (compare.get("inputs") or {}).get("identical") is True
            and (compare.get("inputs") or {}).get("left", {}).get("steps")
            == len(baseline_chunks)
            and (compare.get("inputs") or {}).get("right", {}).get("steps")
            == len(baseline_chunks)
        )
        if same_schedule:
            for side_key in ("left", "right"):
                side = compare.get(side_key)
                if isinstance(side, Mapping):
                    run = _compare_run(
                        side_key,
                        side,
                        baseline_chunks=baseline_chunks,
                        baseline_boundaries=baseline_boundaries,
                    )
                    runs.append(run)
                    seen_ids.add(run["id"])
    else:
        revision = _fingerprint_revision(
            "worker", isolate.get("fingerprint") if isinstance(isolate.get("fingerprint"), Mapping) else None
        )
        if revision:
            source_revisions.append(revision)

    total_tokens = sum(len(chunk.get("ids") or []) for chunk in baseline_chunks)
    pair_changed = list((pair or {}).get("changed_offsets") or [])
    boundary_rail: dict[str, dict[str, Any]] = {}
    trial_runs = [run for run in runs if run["source"] == "trial"]
    for offset in range(1, total_tokens):
        tests: list[dict[str, Any]] = []
        for run in trial_runs:
            if offset in (run["added_offsets"] or []) or offset in (
                run["removed_offsets"] or []
            ):
                tests.append(
                    {
                        "run_id": run["id"],
                        "outcome": run["outcome"],
                        "added": offset in (run["added_offsets"] or []),
                        "removed": offset in (run["removed_offsets"] or []),
                    }
                )
        ranked = sorted(
            tests,
            key=lambda item: (
                0 if item["outcome"] == "pass" else 1 if item["outcome"] == "fail" else 2,
                0 if item["added"] else 1,
            ),
        )
        boundary_rail[str(offset)] = {
            "offset": offset,
            "tested": bool(tests),
            "recorded_boundary": offset in baseline_boundaries,
            "changed_in_pair": offset in pair_changed,
            "tests": tests,
            "preferred_run": ranked[0]["run_id"] if ranked else None,
            "preferred_outcome": ranked[0]["outcome"] if ranked else None,
        }

    artifacts: dict[str, str] = {}
    if export_dir is not None:
        directory = Path(export_dir)
        for name in VIEWER_ARTIFACTS:
            candidate = directory / name
            if candidate.exists():
                artifacts[name] = candidate.read_text(encoding="utf-8")

    return {
        "title": f"toolcall-replay viewer — {trace_display}",
        "trace": {"path": trace_display, "source": trace.get("source")},
        "source_revisions": source_revisions,
        "defaults": {"a": default_a, "b": default_b},
        "runs": runs,
        "total_tokens": total_tokens,
        "boundary_rail": boundary_rail,
        "pair": (
            {
                "changed_offsets": list(pair.get("changed_offsets") or []),
                "distance": pair.get("distance"),
                "stable": pair.get("stable"),
                "passing": (pair.get("passing") or {}).get("schedule_id"),
                "failing": (pair.get("failing") or {}).get("schedule_id"),
            }
            if pair
            else None
        ),
        "search": {
            "status": isolate.get("status"),
            "trials_run": isolate.get("trials_run"),
            "trial_budget": isolate.get("trial_budget"),
            "seed": isolate.get("seed"),
            "stability_runs": isolate.get("stability_runs"),
            "cache_hits": isolate.get("cache_hits"),
        },
        "comparison": compare_summary,
        "replay_commands": _replay_commands(compare, trace_display),
        "artifacts": artifacts,
    }


VIEWER_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { color-scheme: light dark; --border: #8884; --muted: #777; --accent: #2563eb; --pass: #15803d; --fail: #b91c1c; --changed: #b45309; }
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 1rem 1.5rem 3rem; line-height: 1.45; }
h1 { font-size: 1.3rem; margin: 0 0 0.3rem; }
h2 { font-size: 1.05rem; margin: 1.5rem 0 0.5rem; }
h3 { font-size: 0.95rem; margin: 1rem 0 0.4rem; }
.muted { color: var(--muted); font-size: 0.9rem; }
header { border-bottom: 1px solid var(--border); padding-bottom: 0.8rem; }
.selectors { display: flex; flex-wrap: wrap; gap: 1rem; margin: 0.6rem 0; }
label { font-size: 0.9rem; }
select { max-width: min(36rem, 90vw); padding: 0.2rem; }
.verdicts { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.badge { display: inline-block; border: 1px solid var(--border); border-radius: 999px; padding: 0.1rem 0.55rem; font-size: 0.82rem; font-weight: 600; }
.pass { color: var(--pass); border-color: var(--pass); }
.fail { color: var(--fail); border-color: var(--fail); }
.changed { color: var(--changed); border-color: var(--changed); }
.skipped, .untested { color: var(--muted); }
button { font: inherit; cursor: pointer; border: 1px solid var(--border); background: transparent; border-radius: 4px; padding: 0.2rem 0.5rem; color: inherit; }
button:disabled { opacity: 0.45; cursor: not-allowed; }
button[aria-pressed="true"] { border-color: var(--accent); color: var(--accent); font-weight: 600; }
.token-strip { border: 1px solid var(--border); border-radius: 6px; padding: 0.6rem; margin-top: 0.5rem; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; overflow-x: auto; }
.chunk { display: inline-block; vertical-align: top; white-space: pre-wrap; border: 1px dashed var(--border); padding: 0.15rem 0.3rem; margin: 0.15rem 0; }
.chunk-id { display: block; color: var(--muted); font-size: 0.7rem; }
.divider { margin: 0 0.15rem; padding: 0.1rem 0.3rem; font-family: inherit; font-size: 0.78rem; }
.divider.changed { font-weight: 700; border-width: 2px; }
.divider.untested { border-style: dotted; }
.strip-controls { display: flex; gap: 0.5rem; align-items: center; margin-top: 0.4rem; }
.boundary-rail { display: flex; flex-wrap: wrap; gap: 0.2rem; margin-top: 0.4rem; }
.rail-button { min-width: 2rem; padding: 0.1rem 0.25rem; font-family: ui-monospace, monospace; font-size: 0.78rem; }
.rail-button.pass { font-weight: 700; }
.rail-button.fail { font-weight: 700; text-decoration: underline; }
.rail-button.changed { outline: 2px solid var(--changed); }
.step-layout { display: flex; gap: 1rem; flex-wrap: wrap; align-items: flex-start; }
.step-list { display: flex; flex-wrap: wrap; gap: 0.3rem; max-width: 18rem; max-height: 16rem; overflow: auto; padding: 0.3rem; border: 1px solid var(--border); border-radius: 6px; }
.step-list button[aria-current="step"] { border-color: var(--accent); color: var(--accent); font-weight: 700; }
.step-detail { flex: 1 1 28rem; border: 1px solid var(--border); border-radius: 6px; padding: 0.6rem 0.8rem; min-width: 0; }
pre, code, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }
pre { white-space: pre-wrap; word-break: break-word; background: #8881; padding: 0.5rem; border-radius: 4px; margin: 0.3rem 0; }
.fragment { margin: 0.2rem 0; }
.comparison-panel { border: 1px solid var(--border); border-radius: 6px; padding: 0.6rem 0.8rem; margin-top: 0.5rem; }
.diff-toggle { display: flex; gap: 0.4rem; }
footer { margin-top: 2rem; border-top: 1px solid var(--border); padding-top: 0.8rem; }
.footer-actions { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; margin-top: 0.5rem; }
dialog { max-width: min(60rem, 92vw); max-height: 80vh; }
dialog pre { max-height: 60vh; overflow: auto; }
.ok { color: var(--pass); font-weight: 600; }
.bad { color: var(--fail); font-weight: 600; }
.warn { color: var(--changed); font-weight: 600; }
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <p id="subtitle" class="muted"></p>
  <p id="source-revisions" class="muted"></p>
  <div class="selectors">
    <label for="run-a">Run A</label>
    <select id="run-a"></select>
    <label for="run-b">Run B</label>
    <select id="run-b"></select>
  </div>
  <div id="verdicts" class="verdicts" aria-live="polite"></div>
</header>
<main>
  <section aria-labelledby="strip-heading">
    <h2 id="strip-heading">Token strip</h2>
    <p class="legend muted">Escaped chunk text with token dividers. <strong>Changed</strong> = boundary differs between Run A and Run B. <strong>Untested</strong> = no measured trial moved that boundary. Click a divider or rail offset to select the matching measured run.</p>
    <div class="strip-controls">
      <button id="strip-prev" type="button">Previous chunks</button>
      <span id="strip-range" class="muted"></span>
      <button id="strip-next" type="button">Next chunks</button>
    </div>
    <div id="token-strip" class="token-strip" aria-label="Escaped token chunks for Run A"></div>
    <div id="boundary-message" class="muted" role="status"></div>
    <h3>Boundary rail (token offsets)</h3>
    <p class="legend muted"><span class="ok">✓ pass</span> · <span class="bad">✗ fail</span> · <span class="muted">• recorded boundary</span> · <span class="warn">□ changed in pair</span> · <span class="muted">? untested</span></p>
    <div id="boundary-rail" class="boundary-rail" role="group" aria-label="Boundary trials by token offset"></div>
  </section>
  <section aria-labelledby="step-heading">
    <h2 id="step-heading">Step viewer</h2>
    <p class="muted">Use the step buttons or the Left/Right arrow keys. Step inputs and emitted fragments are for Run A; partial JSON at a step is shown separately from the final result.</p>
    <div class="step-layout">
      <div id="step-list" class="step-list" role="group" aria-label="Parser steps"></div>
      <div id="step-detail" class="step-detail" aria-live="polite"></div>
    </div>
  </section>
  <section aria-labelledby="compare-heading">
    <h2 id="compare-heading">Comparison</h2>
    <div class="diff-toggle" role="group" aria-label="Diff mode">
      <button id="diff-raw" type="button" aria-pressed="true">Raw diff</button>
      <button id="diff-semantic" type="button" aria-pressed="false">Semantic diff</button>
    </div>
    <div id="comparison-panel" class="comparison-panel" aria-live="polite"></div>
  </section>
</main>
<footer>
  <h2>Artifacts</h2>
  <div id="replay-commands"></div>
  <div class="footer-actions">
    <button id="copy-command" type="button">Copy replay command</button>
    <button id="download-test" type="button">Download test_repro.py</button>
    <button id="open-report" type="button">Open report.md</button>
    <button id="download-report" type="button">Download report.md</button>
    <button id="download-fixture" type="button">Download fixture.json</button>
    <span id="footer-status" class="muted" role="status"></span>
  </div>
  <dialog id="report-dialog" aria-label="Markdown report">
    <h3>report.md</h3>
    <pre id="report-view"></pre>
    <button id="close-report" type="button">Close</button>
  </dialog>
</footer>
<script type="application/json" id="viewer-data">__DATA__</script>
<script>
(function () {
  "use strict";
  var DATA = JSON.parse(document.getElementById("viewer-data").textContent);
  var CHUNK_WINDOW = 12;
  var state = {
    runA: DATA.defaults.a,
    runB: DATA.defaults.b,
    step: 1,
    stripStart: 0,
    diffMode: "raw"
  };
  var runsById = {};
  DATA.runs.forEach(function (run) { runsById[run.id] = run; });

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined && text !== null) { node.textContent = String(text); }
    return node;
  }
  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }
  function byId(id) { return document.getElementById(id); }
  function runA() { return runsById[state.runA]; }
  function runB() { return runsById[state.runB]; }
  function j(value) { return JSON.stringify(value); }
  function outcomeClass(outcome) {
    if (outcome === "pass") { return "pass"; }
    if (outcome === "fail" || outcome === "other_failure" || outcome === "error") { return "fail"; }
    return "skipped";
  }
  function verdictLabel(value) {
    if (!value) { return "NOT EVALUATED"; }
    return String(value).toUpperCase();
  }
  function verdictClass(value) {
    if (value === "pass") { return "pass"; }
    if (value === "fail") { return "fail"; }
    return "skipped";
  }
  function eventsByStep(run) {
    var map = {};
    (run.events || []).forEach(function (event) {
      var step = event.step;
      if (!map[step]) { map[step] = []; }
      map[step].push(event);
    });
    return map;
  }
  function assembleUntil(run, maxStep) {
    var calls = {};
    (run.events || []).forEach(function (event) {
      if (maxStep !== null && event.step > maxStep) { return; }
      var index = event.index;
      if (!calls[index]) { calls[index] = { name: null, arguments: null, fragments: [] }; }
      var call = calls[index];
      if (event.name !== undefined && event.name !== null) {
        call.name = (call.name || "") + event.name;
      }
      if (event.arguments !== undefined && event.arguments !== null) {
        call.arguments = (call.arguments !== null ? call.arguments : "") + event.arguments;
        call.fragments.push({ step: event.step, text: event.arguments });
      }
    });
    return calls;
  }
  function partialJsonStatus(raw) {
    if (raw === null || raw === undefined) {
      return { ok: null, text: "no argument text yet" };
    }
    if (raw === "") {
      return { ok: false, text: "empty argument string (not valid JSON)" };
    }
    try {
      var value = JSON.parse(raw);
      return { ok: true, text: "valid JSON object so far: " + j(value) };
    } catch (err) {
      return { ok: false, text: "invalid or partial JSON: " + err.message };
    }
  }
  function normalizedEventsAt(run, step) {
    var grouped = eventsByStep(run)[step] || [];
    return grouped.map(function (event) {
      var copy = { index: event.index };
      if (event.name !== undefined && event.name !== null) { copy.name = event.name; }
      if (event.arguments !== undefined && event.arguments !== null) { copy.arguments = event.arguments; }
      return copy;
    });
  }
  function firstEmissionDiff(a, b) {
    var steps = {};
    (a.events || []).forEach(function (e) { steps[e.step] = true; });
    (b.events || []).forEach(function (e) { steps[e.step] = true; });
    var ordered = Object.keys(steps).map(Number).sort(function (x, y) { return x - y; });
    for (var i = 0; i < ordered.length; i += 1) {
      var step = ordered[i];
      if (j(normalizedEventsAt(a, step)) !== j(normalizedEventsAt(b, step))) {
        return step;
      }
    }
    return null;
  }
  function boundaryDiff(a, b) {
    var inA = {}; var inB = {};
    (a.boundaries || []).forEach(function (o) { inA[o] = true; });
    (b.boundaries || []).forEach(function (o) { inB[o] = true; });
    var added = []; var removed = [];
    Object.keys(inB).map(Number).sort(function (x, y) { return x - y; }).forEach(function (o) {
      if (!inA[o]) { added.push(o); }
    });
    Object.keys(inA).map(Number).sort(function (x, y) { return x - y; }).forEach(function (o) {
      if (!inB[o]) { removed.push(o); }
    });
    return { added: added, removed: removed };
  }
  function deepEqual(a, b) {
    if (a === b) { return true; }
    if (a === null || b === null || typeof a !== typeof b) { return false; }
    if (Array.isArray(a) || Array.isArray(b)) {
      if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) { return false; }
      for (var i = 0; i < a.length; i += 1) { if (!deepEqual(a[i], b[i])) { return false; } }
      return true;
    }
    if (typeof a === "object") {
      var ka = Object.keys(a).sort(); var kb = Object.keys(b).sort();
      if (!deepEqual(ka, kb)) { return false; }
      for (var k = 0; k < ka.length; k += 1) { if (!deepEqual(a[ka[k]], b[ka[k]])) { return false; } }
      return true;
    }
    return false;
  }

  function populateSelects() {
    ["run-a", "run-b"].forEach(function (id) {
      var select = byId(id);
      clear(select);
      DATA.runs.forEach(function (run) {
        var option = el("option", "", run.id + " — " + run.label + " [" + run.outcome + "]");
        option.value = run.id;
        select.appendChild(option);
      });
    });
    byId("run-a").value = state.runA;
    byId("run-b").value = state.runB;
  }

  function renderHeader() {
    byId("title").textContent = DATA.title;
    var subtitle = DATA.trace.source
      ? "Source: " + DATA.trace.source + " · Trace: " + DATA.trace.path
      : "Trace: " + DATA.trace.path;
    if (DATA.search) {
      subtitle += " · Search: " + DATA.search.status + " (" + DATA.search.trials_run +
        " of " + DATA.search.trial_budget + " trials, seed " + DATA.search.seed +
        ", stability runs " + DATA.search.stability_runs + ")";
    }
    byId("subtitle").textContent = subtitle;
    byId("source-revisions").textContent = DATA.source_revisions.length
      ? "Source revisions: " + DATA.source_revisions.join("  |  ")
      : "Source revisions: not recorded";
    var verdicts = byId("verdicts");
    clear(verdicts);
    [["A", runA()], ["B", runB()]].forEach(function (pair) {
      var label = pair[0]; var run = pair[1];
      var group = el("span", "verdicts");
      group.appendChild(el("strong", "", label + " " + run.id + ": "));
      var jsonBadge = el("span", "badge " + verdictClass(run.json_verdict), "JSON: " + verdictLabel(run.json_verdict));
      var schemaBadge = el("span", "badge " + verdictClass(run.schema_verdict), "SCHEMA: " + verdictLabel(run.schema_verdict));
      var outcomeBadge = el("span", "badge " + outcomeClass(run.outcome), "OUTCOME: " + String(run.outcome || "unknown").toUpperCase());
      group.appendChild(jsonBadge);
      group.appendChild(el("span", "", " "));
      group.appendChild(schemaBadge);
      group.appendChild(el("span", "", " "));
      group.appendChild(outcomeBadge);
      verdicts.appendChild(group);
    });
  }

  function chunkOffsets(run) {
    var offsets = []; var total = 0;
    (run.chunks || []).forEach(function (chunk) {
      total += (chunk.ids || []).length;
      offsets.push(total);
    });
    return offsets;
  }

  function selectBoundary(offset) {
    var info = DATA.boundary_rail[String(offset)];
    var message = byId("boundary-message");
    if (!info || !info.tested || !info.preferred_run) {
      message.textContent = "Boundary " + offset + ": untested — no measured trial moved or added this boundary.";
      return;
    }
    var target = info.preferred_run;
    if (target === state.runA) {
      state.runA = DATA.defaults.a;
      if (state.runA === target) {
        state.runA = DATA.defaults.b;
      }
    }
    state.runB = target;
    byId("run-a").value = state.runA;
    byId("run-b").value = state.runB;
    message.textContent = "Boundary " + offset + ": selected measured run " + target +
      " (" + info.preferred_outcome + ") as Run B; " + info.tests.length + " measured trial(s) changed this boundary.";
    renderAll();
  }

  function renderTokenStrip() {
    var a = runA(); var b = runB();
    var strip = byId("token-strip");
    clear(strip);
    var chunks = a.chunks || [];
    var maxStart = Math.max(0, chunks.length - CHUNK_WINDOW);
    if (state.stripStart > maxStart) { state.stripStart = maxStart; }
    if (state.stripStart < 0) { state.stripStart = 0; }
    var end = Math.min(chunks.length, state.stripStart + CHUNK_WINDOW);
    byId("strip-range").textContent = "Chunks " + (chunks.length ? state.stripStart + 1 : 0) +
      "–" + end + " of " + chunks.length + " (window " + CHUNK_WINDOW + ")";
    byId("strip-prev").disabled = state.stripStart <= 0;
    byId("strip-next").disabled = state.stripStart >= maxStart;
    var offsets = chunkOffsets(a);
    var diff = boundaryDiff(a, b);
    var changedSet = {};
    diff.added.concat(diff.removed).forEach(function (o) { changedSet[o] = true; });
    for (var i = state.stripStart; i < end; i += 1) {
      var chunk = chunks[i];
      var piece = el("span", "chunk");
      piece.appendChild(el("span", "", "#" + (i + 1) + " " + j(chunk.text)));
      piece.appendChild(el("span", "chunk-id", "ids " + j(chunk.ids || [])));
      strip.appendChild(piece);
      if (i < chunks.length - 1) {
        var offset = offsets[i];
        var rail = DATA.boundary_rail[String(offset)];
        var classes = "divider";
        if (changedSet[offset]) { classes += " changed"; }
        if (rail && !rail.tested) { classes += " untested"; }
        var divider = el("button", classes, "| " + offset);
        divider.type = "button";
        divider.title = "Token boundary after " + offset + " tokens" +
          (changedSet[offset] ? " (differs between A and B)" : "") +
          (rail && !rail.tested ? " (untested)" : "");
        divider.setAttribute("aria-label", divider.title + "; click to select matching measured run");
        divider.addEventListener("click", (function (off) {
          return function () { selectBoundary(off); };
        })(offset));
        strip.appendChild(divider);
      }
    }
    var railNode = byId("boundary-rail");
    clear(railNode);
    Object.keys(DATA.boundary_rail).map(Number).sort(function (x, y) { return x - y; }).forEach(function (offset) {
      var info = DATA.boundary_rail[String(offset)];
      if (offset > 64 && !info.changed_in_pair && !info.tested) { return; }
      var cls = "rail-button";
      if (!info.tested) { cls += " untested"; }
      if (info.tested) {
        if (info.tests.some(function (t) { return t.outcome === "pass"; })) { cls += " pass"; }
        else { cls += " fail"; }
      }
      if (info.changed_in_pair) { cls += " changed"; }
      var symbol = !info.tested ? "?" : (info.tests.some(function (t) { return t.outcome === "pass"; }) ? "✓" : "✗");
      var label = offset + " " + symbol;
      var button = el("button", cls, label);
      button.type = "button";
      button.title = "Offset " + offset + ": " + (info.tested ? info.tests.length + " measured trial(s); " + info.tests.map(function (t) { return t.run_id + "=" + t.outcome; }).join(", ") : "untested") +
        (info.recorded_boundary ? "; recorded boundary" : "") +
        (info.changed_in_pair ? "; changed in failing/passing pair" : "");
      button.setAttribute("aria-label", button.title);
      button.addEventListener("click", (function (off) {
        return function () { selectBoundary(off); };
      })(offset));
      railNode.appendChild(button);
    });
  }

  function selectStep(step) {
    var count = (runA().chunks || []).length;
    state.step = Math.max(1, Math.min(count || 1, step));
    renderStepList();
    renderStepDetail();
  }

  function renderStepList() {
    var list = byId("step-list");
    clear(list);
    var count = (runA().chunks || []).length;
    if (state.step > count) { state.step = count || 1; }
    for (var step = 1; step <= count; step += 1) {
      var button = el("button", "", String(step));
      button.type = "button";
      if (step === state.step) {
        button.setAttribute("aria-current", "step");
      }
      button.setAttribute("aria-label", "Step " + step);
      button.addEventListener("click", (function (s) {
        return function () { selectStep(s); };
      })(step));
      list.appendChild(button);
    }
  }

  function renderStepDetail() {
    var a = runA();
    var detail = byId("step-detail");
    clear(detail);
    var chunks = a.chunks || [];
    var step = state.step;
    var chunk = chunks[step - 1];
    if (!chunk) {
      detail.appendChild(el("p", "", "No step data."));
      return;
    }
    detail.appendChild(el("h3", "", "Step " + step + " of " + chunks.length));
    detail.appendChild(el("div", "muted", "Input text (escaped):"));
    detail.appendChild(el("pre", "", j(chunk.text)));
    detail.appendChild(el("div", "muted", "Delta token IDs:"));
    detail.appendChild(el("pre", "", j(chunk.ids || [])));
    detail.appendChild(el("div", "muted", "Emitted tool-call fragments at this step:"));
    var stepEvents = (a.events || []).filter(function (event) { return event.step === step; });
    if (!stepEvents.length) {
      detail.appendChild(el("p", "muted", "No tool-call fragments emitted at this step."));
    } else {
      stepEvents.forEach(function (event) {
        var line = "index " + event.index;
        if (event.name !== undefined && event.name !== null) { line += " name=" + j(event.name); }
        if (event.arguments !== undefined && event.arguments !== null) { line += " arguments=" + j(event.arguments); }
        detail.appendChild(el("div", "fragment mono", line));
      });
    }
    detail.appendChild(el("h3", "", "Accumulated call at step " + step));
    var partialCalls = assembleUntil(a, step);
    var keys = Object.keys(partialCalls).sort(function (x, y) { return Number(x) - Number(y); });
    if (!keys.length) {
      detail.appendChild(el("p", "muted", "No tool call started by this step."));
      detail.appendChild(el("div", "muted", "Partial JSON at step " + step + ": no argument text yet"));
    } else {
      keys.forEach(function (key) {
        var call = partialCalls[key];
        detail.appendChild(el("div", "", "Call " + key + ": name=" + j(call.name) + " accumulated arguments=" + j(call.arguments)));
        var status = partialJsonStatus(call.arguments);
        var cls = status.ok === true ? "ok" : (status.ok === false ? "warn" : "muted");
        detail.appendChild(el("div", cls, "Partial JSON at step " + step + ": " + status.text));
        if (call.fragments.length) {
          call.fragments.forEach(function (fragment) {
            detail.appendChild(el("div", "fragment muted", "step " + fragment.step + " fragment=" + j(fragment.text)));
          });
        }
      });
    }
    detail.appendChild(el("h3", "", "Final result (all steps)"));
    var finalCalls = a.calls || [];
    if (!finalCalls.length) {
      detail.appendChild(el("p", "muted", "No final tool calls."));
    } else {
      finalCalls.forEach(function (call) {
        var ok = call.json_valid === true;
        detail.appendChild(el("div", "", "Call " + call.index + ": name=" + j(call.name) + " final arguments=" + j(call.arguments)));
        detail.appendChild(el("div", ok ? "ok" : "bad", ok ? "Final JSON: valid object " + j(call.value) : "Final JSON: INVALID — not a JSON object"));
      });
    }
    detail.appendChild(el("div", "muted", "Final checks: JSON=" + verdictLabel(a.json_verdict) + ", schema=" + verdictLabel(a.schema_verdict) + ", findings=" + j(a.findings || [])));
  }

  function renderComparison() {
    var a = runA(); var b = runB();
    byId("diff-raw").setAttribute("aria-pressed", state.diffMode === "raw" ? "true" : "false");
    byId("diff-semantic").setAttribute("aria-pressed", state.diffMode === "semantic" ? "true" : "false");
    var panel = byId("comparison-panel");
    clear(panel);
    panel.appendChild(el("div", "", "Comparing Run A: " + a.id + " vs Run B: " + b.id));
    var diff = boundaryDiff(a, b);
    panel.appendChild(el("div", "", "Boundary difference between A and B: added " + j(diff.added) + ", removed " + j(diff.removed)));
    panel.appendChild(el("div", "muted", "Intermediate partial JSON strings are shown in the step viewer; this comparison uses complete final calls unless the raw emission diff is selected."));
    if (state.diffMode === "raw") {
      var firstStep = firstEmissionDiff(a, b);
      panel.appendChild(el("h3", "", "Raw diff"));
      panel.appendChild(el("div", "", firstStep === null ? "Emission differences: none" : "First emission difference: step " + firstStep));
      if (firstStep !== null) {
        panel.appendChild(el("div", "muted", "Run A emissions at step " + firstStep + ":"));
        var aStep = normalizedEventsAt(a, firstStep);
        panel.appendChild(el("pre", "", aStep.length ? j(aStep) : "(none)"));
        panel.appendChild(el("div", "muted", "Run B emissions at step " + firstStep + ":"));
        var bStep = normalizedEventsAt(b, firstStep);
        panel.appendChild(el("pre", "", bStep.length ? j(bStep) : "(none)"));
      }
      var aCalls = assembleUntil(a, null); var bCalls = assembleUntil(b, null);
      var indexes = {};
      Object.keys(aCalls).forEach(function (k) { indexes[k] = true; });
      Object.keys(bCalls).forEach(function (k) { indexes[k] = true; });
      Object.keys(indexes).sort(function (x, y) { return Number(x) - Number(y); }).forEach(function (idx) {
        var ac = aCalls[idx] || { name: null, arguments: null };
        var bc = bCalls[idx] || { name: null, arguments: null };
        var aStatus = partialJsonStatus(ac.arguments);
        var bStatus = partialJsonStatus(bc.arguments);
        panel.appendChild(el("div", "", "Call " + idx + " raw: A=" + j(ac.arguments) + " (" + aStatus.text + ") vs B=" + j(bc.arguments) + " (" + bStatus.text + ")"));
      });
      panel.appendChild(el("div", "", "Findings: A=" + j(a.findings || []) + " vs B=" + j(b.findings || []) + "; status: A=" + a.status + ", B=" + b.status));
    } else {
      panel.appendChild(el("h3", "", "Semantic diff"));
      var saCalls = assembleUntil(a, null); var sbCalls = assembleUntil(b, null);
      var semanticIndexes = {};
      Object.keys(saCalls).forEach(function (k) { semanticIndexes[k] = true; });
      Object.keys(sbCalls).forEach(function (k) { semanticIndexes[k] = true; });
      var allEqual = true;
      Object.keys(semanticIndexes).sort(function (x, y) { return Number(x) - Number(y); }).forEach(function (idx) {
        var ac = saCalls[idx]; var bc = sbCalls[idx];
        if (!ac || !bc) {
          allEqual = false;
          panel.appendChild(el("div", "bad", "Call " + idx + ": only present in one run."));
          return;
        }
        var aV = partialJsonStatus(ac.arguments); var bV = partialJsonStatus(bc.arguments);
        var equal = ac.name === bc.name && aV.ok === true && bV.ok === true && deepEqual(JSON.parse(ac.arguments), JSON.parse(bc.arguments));
        if (!equal) { allEqual = false; }
        panel.appendChild(el("div", equal ? "ok" : "bad", "Call " + idx + " semantic: " + (equal ? "EQUAL" : "DIFFERENT")));
        panel.appendChild(el("div", "muted", "A decoded value: " + (aV.ok === true ? j(JSON.parse(ac.arguments)) : aV.text)));
        panel.appendChild(el("div", "muted", "B decoded value: " + (bV.ok === true ? j(JSON.parse(bc.arguments)) : bV.text)));
      });
      var findingsEqual = j(a.findings || []) === j(b.findings || []);
      var equivalent = allEqual && findingsEqual && a.status === b.status;
      panel.appendChild(el("div", equivalent ? "ok" : "bad", "Final semantic equivalence: " + (equivalent ? "YES" : "NO") + " (findings equal: " + findingsEqual + ", status A=" + a.status + ", B=" + b.status + ")"));
      panel.appendChild(el("div", "", "JSON verdict: A=" + verdictLabel(a.json_verdict) + " vs B=" + verdictLabel(b.json_verdict) + "; schema verdict: A=" + verdictLabel(a.schema_verdict) + " vs B=" + verdictLabel(b.schema_verdict)));
    }
  }

  function renderCommands() {
    var node = byId("replay-commands");
    clear(node);
    node.appendChild(el("div", "muted", "Replay commands:"));
    (DATA.replay_commands || []).forEach(function (command) {
      node.appendChild(el("pre", "", command));
    });
  }

  function artifact(name) {
    return Object.prototype.hasOwnProperty.call(DATA.artifacts || {}, name) ? DATA.artifacts[name] : null;
  }
  function setFooterStatus(text) { byId("footer-status").textContent = text; }

  function copyReplayCommand() {
    var text = (DATA.replay_commands || []).join("\n");
    if (!text) { setFooterStatus("No replay command available."); return; }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () {
        setFooterStatus("Copied replay command.");
      }).catch(function () { fallbackCopy(text); });
    } else {
      fallbackCopy(text);
    }
  }
  function fallbackCopy(text) {
    var area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "readonly");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    var ok = false;
    try { ok = document.execCommand("copy"); } catch (err) { ok = false; }
    document.body.removeChild(area);
    setFooterStatus(ok ? "Copied replay command." : "Copy failed; select the command text above.");
  }
  function downloadArtifact(name) {
    var text = artifact(name);
    if (text === null) { setFooterStatus(name + " is not attached to this viewer."); return; }
    var blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var link = document.createElement("a");
    link.href = url;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    setFooterStatus("Downloaded " + name + ".");
  }
  function openReport() {
    var text = artifact("report.md");
    if (text === null) { setFooterStatus("report.md is not attached to this viewer."); return; }
    byId("report-view").textContent = text;
    var dialog = byId("report-dialog");
    if (typeof dialog.showModal === "function") {
      if (!dialog.open) { dialog.showModal(); }
    } else {
      dialog.setAttribute("open", "open");
    }
  }
  function setupFooter() {
    byId("copy-command").addEventListener("click", copyReplayCommand);
    byId("download-test").addEventListener("click", function () { downloadArtifact("test_repro.py"); });
    byId("download-report").addEventListener("click", function () { downloadArtifact("report.md"); });
    byId("download-fixture").addEventListener("click", function () { downloadArtifact("fixture.json"); });
    byId("open-report").addEventListener("click", openReport);
    byId("close-report").addEventListener("click", function () {
      var dialog = byId("report-dialog");
      if (typeof dialog.close === "function") { dialog.close(); } else { dialog.removeAttribute("open"); }
    });
    if (artifact("test_repro.py") === null) {
      byId("download-test").disabled = true;
      byId("download-test").title = "test_repro.py was not attached to this viewer";
    }
    if (artifact("report.md") === null) {
      byId("open-report").disabled = true;
      byId("download-report").disabled = true;
      byId("open-report").title = "report.md was not attached to this viewer";
    }
    if (artifact("fixture.json") === null) {
      byId("download-fixture").disabled = true;
    }
  }

  function renderAll() {
    renderHeader();
    renderTokenStrip();
    renderStepList();
    renderStepDetail();
    renderComparison();
  }

  populateSelects();
  renderCommands();
  setupFooter();
  byId("run-a").addEventListener("change", function (event) {
    state.runA = event.target.value;
    state.stripStart = 0;
    renderAll();
  });
  byId("run-b").addEventListener("change", function (event) {
    state.runB = event.target.value;
    renderAll();
  });
  byId("strip-prev").addEventListener("click", function () {
    state.stripStart = Math.max(0, state.stripStart - CHUNK_WINDOW);
    renderTokenStrip();
  });
  byId("strip-next").addEventListener("click", function () {
    state.stripStart = state.stripStart + CHUNK_WINDOW;
    renderTokenStrip();
  });
  byId("diff-raw").addEventListener("click", function () {
    state.diffMode = "raw";
    renderComparison();
  });
  byId("diff-semantic").addEventListener("click", function () {
    state.diffMode = "semantic";
    renderComparison();
  });
  document.addEventListener("keydown", function (event) {
    var target = event.target;
    if (target && target.tagName && /^(INPUT|SELECT|TEXTAREA)$/.test(target.tagName)) { return; }
    if (event.key === "ArrowRight" || event.key === "ArrowDown") {
      selectStep(state.step + 1);
      event.preventDefault();
    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
      selectStep(state.step - 1);
      event.preventDefault();
    } else if (event.key === "Home") {
      selectStep(1);
      event.preventDefault();
    } else if (event.key === "End") {
      selectStep((runA().chunks || []).length);
      event.preventDefault();
    }
  });
  renderAll();
})();
</script>
</body>
</html>
'''


def render_viewer_html(data: Mapping[str, Any]) -> str:
    encoded = (
        json.dumps(data, ensure_ascii=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    title = str(data.get("title") or "toolcall-replay viewer")
    safe_title = (
        title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return (
        VIEWER_TEMPLATE.replace("__TITLE__", safe_title).replace("__DATA__", encoded)
    )


def generate_viewer(
    isolate: Mapping[str, Any],
    out_path: str | Path,
    *,
    compare: Mapping[str, Any] | None = None,
    export_dir: str | Path | None = None,
) -> dict[str, Any]:
    data = build_viewer_data(isolate, compare=compare, export_dir=export_dir)
    html = render_viewer_html(data)
    destination = Path(out_path)
    if destination.exists() and destination.is_dir():
        raise ViewerError(
            "VIEWER_OUTPUT_ERROR",
            f"output path is a directory: {destination.name}",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")
    display_out = (
        destination.name if destination.is_absolute() else str(out_path)
    )
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "command": "visualize",
        "status": "generated",
        "exit_code": 0,
        "error": None,
        "out_file": display_out,
        "bytes": len(html.encode("utf-8")),
        "runs": len(data["runs"]),
        "source_revisions": list(data["source_revisions"]),
        "defaults": dict(data["defaults"]),
        "boundary_offsets": len(data["boundary_rail"]),
        "artifacts": sorted(data["artifacts"]),
        "offline": True,
    }
