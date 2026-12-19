# Toolcall Replay

**A local debugger for streaming tool calls in vLLM.** Give an inference engineer a captured sequence of parser inputs. Show what the parser emitted, find a small change in chunk boundaries that changes the result, and export a regression test another engineer can run without model weights.

Start with one concrete question. **Can the same generated tokens produce a valid tool call in one grouping and broken JSON in another?**

## Start here

Work in `/Users/islam/Documents/pretext/toolcall-replay`. The sibling directory `../vllm-e8m0-fix` is an existing contribution checkout. Use it as a read-only reference. Use Python 3.12 and uv for this project. The local CLI name is `toolcall-replay`. Check package availability before publishing. The earlier name belongs to an [unrelated package on PyPI](https://pypi.org/project/tracekit/).

| Build | Deliverable | Approximate focused sessions |
| --- | --- | --- |
| 0. Prove feasibility | Run one historical parser on the five inputs below | 1–2 |
| 1. Inspect | Explain an existing failure from disk on a Mac | 1–2 |
| 2. Replay | Run two parser revisions against the same input, in separate environments | 2–3 |
| 3. Isolate | Find and show a passing and failing grouping of the same tokens | 2–3 |
| 4. Export | Generate a standalone pytest regression and Markdown report | 1–2 |
| 5. Visualize | Open the comparison as an interactive local HTML file | 2–3 |
| 6. Capture | Record a fresh trace from an instrumented vLLM process and replay it | 3–5 |

These are estimates for one person. Treat 0–4 as the developer preview. Share the first exported test with a second developer before expanding the UI. The most uncertain work is getting an older parser to import on Apple Silicon and reproducing its exact inputs.

## The first 45 seconds of the demo

1. Open a trace for `read_pdf(page=1)`. The raw text includes both closing tags. The assembled arguments end at `{"page": 1`.
2. Step to the last nonempty chunk. It finishes the parameter and closes the function in the same step. The legacy parser returns the parameter and loses the final brace.
3. Move one boundary. Keep the token IDs and decoded text identical. Show the passing replay next to the failing one.
4. Switch to a newer parser and replay the original grouping. Show the actual typed value of `page` and whether it matches the schema.
5. Export a pytest file and run it against both builds. The failure points to the missing brace. The test runs on a CPU.

Treat this as the target demo. Only show a successful split or fixed revision once it has been measured. The original report and follow-up establish the historical behavior. [vLLM issue #45256](https://github.com/vllm-project/vllm/issues/45256) · [Upstream regression PR #46274](https://github.com/vllm-project/vllm/pull/46274)

## 0. Prove the riskiest part first

Create a small standalone probe that imports the historical parser and feeds it the following fixture. Make the probe the first integration test once it works. Save the JSON as `fixtures/qwen3/read_pdf.json`. The five text and ID pairs and the observed fragments are from [the upstream reproduction](https://github.com/vllm-project/vllm/issues/45256). The version is the reporter's environment. Verify it locally before assigning it a known failing revision.

```json
{
  "schema_version": 1,
  "source": "https://github.com/vllm-project/vllm/issues/45256",
  "kind": "parser_fixture",
  "engine": {"name": "vllm", "reported_version": "0.22.1", "parser": "qwen3_coder"},
  "tokenizer": {"kind": "stub", "vocab": {"<tool_call>": 248058, "</tool_call>": 248059}},
  "request": {
    "model": "dummy",
    "messages": [],
    "tool_choice": "auto",
    "tools": [{
      "type": "function",
      "function": {
        "name": "read_pdf",
        "parameters": {"type": "object", "properties": {"page": {"type": "integer"}}}
      }
    }]
  },
  "chunks": [
    {"text": "\n\n<tool_call>", "ids": [271, 248058]},
    {"text": "\n<function=read_pdf>\n<", "ids": [198, 27, 1628, 86779, 38623, 29, 198, 27]},
    {"text": "parameter=page>\n1\n</", "ids": [15704, 28, 2799, 29, 198, 16, 198, 510]},
    {"text": "parameter>\n</function>\n</tool_call>", "ids": [15704, 29, 198, 510, 1628, 29, 198, 248059]},
    {"text": "", "ids": [248046], "finished": true}
  ],
  "observed": [
    {"step": 2, "index": 0, "name": "read_pdf", "arguments": ""},
    {"step": 3, "index": 0, "arguments": "{"},
    {"step": 4, "index": 0, "arguments": "\"page\": 1"}
  ],
  "expected": [{"index": 0, "name": "read_pdf", "arguments": {"page": 1}}]
}
```

### Run the historical parser

- Start with the [v0.22.1 implementation](https://github.com/vllm-project/vllm/blob/v0.22.1/vllm/tool_parsers/qwen3coder_tool_parser.py). Install the tagged source in its own environment. For import-only development on the Mac, try the upstream empty-device build below. If imports require compiled extensions, run the adapter in a Linux CPU environment. The CLI and viewer should still run natively on the Mac. [vLLM installation notes](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/index.html)
- Build a `ChatCompletionRequest` from the request object. Pass a tokenizer stub with `get_vocab()` and the parsed tools to `Qwen3CoderToolParser`. Reset the parser and request for every trial.
- In order, call `extract_tool_calls_streaming` with previous, current and delta text, previous, current and delta token IDs, and the request. Current equals previous plus delta. Include the final empty text chunk because it carries a token ID.
- Print each emitted tool index, name and argument fragment with escaped whitespace. Collect the full result before parsing JSON. Compare it with the recorded observation. The adapter must only receive input fields. Keep expected and observed outputs in the parent process.
- Record the exact commit, Python version, dependency lock, OS and import command. If the tag behaves differently, check the pre-fix source history and record the discrepancy. Preserve the measured result. A recorded observation alone proves only that the inspector works.

Example setup from the project directory, for the first experiment. These commands are proposed and have not been run. Keep large checkouts outside the app directory.

```bash
git clone --depth 1 --branch v0.22.1 https://github.com/vllm-project/vllm.git ../toolcall-vllm-0221
uv venv --python 3.12 .venv-legacy
VLLM_TARGET_DEVICE=empty uv pip install --python .venv-legacy/bin/python -e ../toolcall-vllm-0221
.venv-legacy/bin/python -c 'from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser'
```

**Exit test** — Run the same fixture twice in fresh parser instances. Both runs emit the same name and argument fragments after normalizing generated IDs. Save a failing run with its verified revision. If installation takes more than a session, build the inspector against the recorded data while keeping live replay as an open milestone.

## 1. Make trace inspection boring and reliable

Bootstrap a Python package with a console entry point and pytest. Start with plain JSON files and a CLI. Add each directory when its milestone arrives.

```text
toolcall-replay/
  PLAN.md
  pyproject.toml
  uv.lock
  fixtures/qwen3/read_pdf.json
  src/toolcall_replay/
    cli.py                 command options, formatting and exit codes
    trace.py               versioned input validation
    assemble.py            ordered fragments to complete calls
    compare.py             typed comparisons and findings
    runner.py              launch a selected parser worker
    schedules.py           regroup inputs with verified boundaries
    minimize.py            reduce a failing example
    export.py              pytest and Markdown output
    report.py              local interactive HTML
  adapters/
    vllm_legacy.py         historical ToolParser interface
    vllm_current.py        unified parser interface
    capture.py             opt-in instrumentation
  tests/
    unit/
    integration/
```

Use Pydantic for the trace contract and a JSON Schema validator for tool arguments. Keep the core package importable without torch, vLLM, a tokenizer download, a network connection or a GPU. Use the standard library for the CLI and subprocess protocol until a concrete feature warrants another dependency.

### Data and verdicts

1. Use one-based steps and zero-based call indexes. In v1, support one completion choice per file and multiple interleaved calls within it. Preserve ordering within a step. Store IDs as integers and preserve all text exactly, including whitespace and empty strings.
2. Combine tool deltas **by call index**. Append name and argument fragments only when present. Distinguish an absent fragment, an empty string and the JSON object `{}`. Retain the step that emitted each fragment. IDs generated by a server can vary between runs.
3. Validate after the final event. Check completion, expected tool count and order, names, valid JSON, schema, then expected values when provided. Record independent findings. Treat a missing finish event as an incomplete capture. Never execute a tool from a trace.
4. Keep decoded value types. A follow-up on #45256 reported the string `"1"` in a successful JSON parse. The fixture expects integer `1`. Report JSON validity and the type mismatch separately. An exported test focused on the brace checks JSON syntax. A separate contract test can check the page type.
5. Label where each result came from — recorded, replayed or synthetic. Report insufficient evidence when the input lacks a required layer. A visible client error alone cannot identify which component caused it.

**CLI contract** — Exit 0 when specified checks pass, 1 for a reproduced mismatch, 2 for an invalid trace, unavailable adapter or incomplete evaluation. Emit one JSON result on stdout with `--json`. Route diagnostics to stderr. Use stable error codes such as `INVALID_ARGUMENT_JSON`, `SCHEMA_MISMATCH`, `MISSING_CALL` and `INCOMPLETE_TRACE`.

**Exit test** — `toolcall-replay inspect fixtures/qwen3/read_pdf.json` reads the recorded fragments, prints the malformed arguments and exits 1. A companion fixture with the closing brace and integer value passes. Test split names, escaped quotes, Unicode, multiple interleaved calls, empty final deltas, invalid indexes and truncated files.

## 2. Replay across vLLM revisions

Use a parent process and isolated Python workers. Each worker imports one vLLM revision. The parent owns validation, comparisons, results and reports. Configure the worker executable and adapter locally. A trace file supplies data only.

```text
                               ┌─ recorded fragments ───────┐
trace → validate → input only ─┼─ legacy worker → deltas ───┼→ assemble → evaluate → compare
                               └─ current worker → deltas ──┘
```

- Use a JSON request and result over stdin/stdout. Redirect library logging to stderr. Give every run a timeout and return adapter errors separately from parser failures. Start one process per version for a sweep, creating fresh parser state for each schedule.
- Return the exact environment fingerprint, source revision, adapter interface, schedule, ordered output events, finish status and any exception. Strip transient call IDs from comparisons while retaining their original values locally.
- Support two comparisons. **Same build, different grouping** tests sensitivity to boundaries. **Same grouping, different builds** tests a change in behavior. If tokenizers, schemas or parser layers differ, surface those differences in the report. Change one variable at a time when claiming causality.
- First compare at the tool parser boundary where possible. For a full serving trace, compare before and after server filtering separately. A legitimate parallel-call filter can remove a call. Label it as filtered when captured evidence supports that conclusion.

### Navigation in your existing checkout

These paths are relative to `../vllm-e8m0-fix`, inspected at `a8f6a7ada58c7e1a999d4b01c9dfe496b40ae708`. Pin any actual replay worker to its own tested commit. Recheck signatures when changing versions.

| File | Read it for |
| --- | --- |
| `vllm/parser/parser_manager.py` | `ParserManager.get_parser` returns the parser class for the requested configuration. |
| `vllm/tool_parsers/qwen3_engine_tool_parser.py` | The Qwen3 tool adapter for this checkout. |
| `vllm/parser/abstract_parser.py` | `parse_delta` consumes text, IDs, request, optional prompt IDs and a finished flag. |
| `vllm/entrypoints/openai/chat_completion/stream_processor.py` | `ChatStreamProcessor.step` calls the parser and applies serving policy. |
| `tests/parser/engine/streaming_helpers.py` | Upstream patterns for driving the parser in tests. |
| `tests/parser/engine/test_qwen3.py` | Fixtures for typed arguments, multi-call streams and #58227. |

**Exit test** — With one command, replay the original schedule against two pinned versions. Save each raw result. The diff identifies the first step where emissions differ and separately compares complete calls. Different emission timing alone can produce equivalent final calls.

## 3. Make the failure small enough to explain

This is the feature worth investing in. The output should be two short, reproducible schedules with identical model output and different parser behavior.

### Boundary search

1. Replay the recorded schedule first. If the original failure cannot be reproduced, display that result and stop minimization.
2. Start by merging adjacent recorded chunks. Split a chunk only when there is a verified text-to-token alignment. The stub vocabulary in the first fixture has two entries. To split the fourth chunk, supply a manually verified mapping for its tag boundary or use a pinned tokenizer and verify the text and IDs match the fixture.
3. For the first experiment, separate the closing parameter tag from the closing function tag. Try adjacent legal boundaries around it. Then try fixed widths of 1, 2, 3, 4, 5, 8, 13 and 64 tokens and a seeded set of irregular groupings when supported by the mapping.
4. Assert identical flattened IDs, concatenated text, request, relevant prompt state and termination semantics for every grouping. Preserve terminal events. Avoid decoding token slices independently when a multibyte character or a special token spans chunks. If alignment is ambiguous, restrict the operation to known boundaries.
5. Find the closest passing and failing schedules by number of moved, added or removed boundaries. Show the exact changed offsets. Keep a trial budget, record the seed and cache results by input, build and schedule. Re-run the pair three times with fresh state before calling it stable.

### Content reduction

After finding a schedule pair, optionally remove unrelated complete turns, tools or balanced text spans. Run both schedules after each edit. Keep an edit only when the input remains valid for the case and the same failing call, error category and passing control survive. Reject crashes, timeouts and new errors. Use delta debugging with a run budget and report the smallest observed case. Keep the original trace immutable.

**Exit test** — A regression test asserts the chosen pair has byte-identical joined text and identical token IDs. One emits valid arguments and the other emits the historical malformed arguments. A stable control must give the same final call under every supported grouping. Report an inconclusive search when no pair is found.

## 4. Generate something a maintainer can use

Export a small directory containing `test_repro.py`, `report.md` and, if needed, a fixture and environment lock. The test should depend on pytest and the appropriate parser environment. It should run without the debugger, live server, credentials or model weights.

- Generate the test from an adapter-specific template. Include only the request fields, token inputs and expected behavior needed to exercise the case. Load data as JSON. Quote literals safely.
- For #45256 assert the intended tool was emitted and its final arguments parse as a JSON object containing `page`. Test the integer requirement separately. Run the same assertion on each supported revision using its matching adapter interface.
- Include the command, version fingerprints, observed vs expected result, smallest tested schedule pair and trial counts in the report. State what was measured. A parser-only replay cannot by itself establish why a particular decoding method picked a grouping.
- Default to local files. Real traces can contain file contents, prompts and tool arguments. Token IDs can also reconstruct text. Build public examples from synthetic data or explicitly scrub both text and IDs, regenerate alignment and verify the resulting reproduction before marking it shareable.

**Exit test** — Copy the exported directory to a clean environment with the pinned dependencies already installed. The syntax test fails for the intended reason on the historical build and passes on a verified fixed build. Check the artifact for absolute paths or private inputs. Keep the generated test useful as an upstream contribution.

## 5. Build the visual debugger

Generate one self-contained HTML file from saved results. Inline the local assets and safely encode trace data. Render user-controlled strings as text. This makes the demo usable offline from a laptop. Move to a live server only when streaming capture is useful.

| Screen area | Interaction |
| --- | --- |
| Header | Select two recorded runs, show source revision and display separate JSON and schema verdicts. |
| Token strip | Show escaped text and chunk dividers. Highlight the one changed boundary between two schedules. |
| Step viewer | Move with arrow keys. Show input text and IDs, emitted fragments and the accumulated call at that step. |
| Comparison | Toggle semantic and raw diffs. Separate an intermediate partial JSON string from an invalid final result. |
| Footer | Copy the replay command, download the regression test or open the Markdown report. |

Precompute the boundary trials for the first viewer. Clicking a divider selects the matching measured run. Mark untested positions explicitly. Include a keyboard-accessible step list and text labels for all colors. Keep long traces responsive by rendering the selected window of tokens.

**Exit test** — Open the file offline. A fresh viewer can identify the changed boundary, see what happened to the final brace and find the test without reading the source code.

## 6. Record a real request

Start with a local test harness that constructs a real `ChatStreamProcessor` for one supported revision. Then add an opt-in version-pinned hook to a development server. Pick one synthetic request, a single completion and one tool with no side effects.

- Capture the arguments entering `parse_delta`, its output before policy filters, and `ChatStreamProcessor.step` output after filtering. Save snapshots immediately because later filtering may mutate an existing delta. Preserve `None` events.
- Record a trace ID, choice index, event ordinal, model and tokenizer revision, parser settings, relevant tool schemas, completion status and any prompt state needed for replay. Separate requests before buffering events. If a trace lacks required prompt state, mark that limitation.
- Use per-request storage, bounded buffers and atomic finalization. Mark overflow, cancellation and partial streams incomplete. Logging failures should leave the serving response intact. Keep capture opt-in and local.
- An HTTP-only mode can observe request and response events. Label that mode client-side inspection. It lacks the internal token boundaries required for parser replay. Agent execution status would need its own client event as well.
- Compare two concurrent synthetic requests with distinct tool names. Verify no events cross request boundaries. Replay the captured parser events offline with the same build and compare the reconstructed calls with the original parser output.

**Exit test** — Record once, stop the inference server, disconnect from the network and reproduce the captured parser result. Measure capture overhead with the hook enabled and disabled under the same workload before recommending live use.

## Regression corpus and release criteria

| Case | What to prove | Where to start |
| --- | --- | --- |
| Missing closing brace | A completed call can become invalid JSON when boundaries change. | [#45256](https://github.com/vllm-project/vllm/issues/45256) |
| Quoted markup swallows a call | The final genuine weather call survives preceding prose about tool syntax. | [#58227](https://github.com/vllm-project/vllm/issues/58227) |
| Reasoning and tool marker together | A delta containing both transitions preserves the expected fields. | [#43221](https://github.com/vllm-project/vllm/issues/43221) |
| Speculative decoding extension | Collect raw parser inputs for a fresh case and test whether regrouping alone explains corruption. | [#56077](https://github.com/vllm-project/vllm/issues/56077) |

Treat the last two as research leads. For each case, store provenance and label it as a published report, a reconstructed fixture or an independently reproduced result. Build a control set with no tool call, two interleaved calls, escaped JSON, split Unicode, a cancelled stream and a correctly rejected malformed generation.

**Developer preview** — One independently reproduced historical failure, a verified passing control, a runnable export and a CLI that works offline on the Mac. Run core tests on each change. Run the heavier adapter matrix in pinned environments on demand.

**First public demo** — Show the measured boundary pair, a real version comparison and a generated test in under a minute. Publish only measured figures for replay time, cases reproduced, failing schedules found, false alarms on controls and reduction in trace size. Ask an inference engineer to reproduce a case from the exported folder. Track where they get stuck.

**Scope after that** — If maintainers use the exports, add a second parser family and a CI command that replays a checked-in corpus. If integration developers mostly have HTTP logs, prioritize a clear client-side inspector and a guided capture setup. Existing vLLM tests and [vLLM-VCR](https://github.com/neuralmagic/vllm-vcr) are worth reusing. The distinctive feature here is the small passing/failing pair and the regression test.

## First coding prompt

> Work inside `/Users/islam/Documents/pretext/toolcall-replay`. Read PLAN.md and implement milestones 0 and 1. Use the embedded fixture verbatim. First try the historical parser in an isolated environment and record the exact revision and actual emitted fragments. Keep the existing vLLM contribution checkout read-only. Create a uv-managed Python 3.12 CLI with a validated trace model, call assembly by index, independent JSON and schema checks, and an inspect command with human and JSON output. Keep vLLM outside the core dependencies. Add tests for the published failure, a passing control, a string page value, empty terminal text, interleaved calls and a truncated trace. Run the tests and show the inspect output and exit codes. Clearly distinguish results read from disk from results produced by running the parser. Stop after these two milestones and summarize any unresolved import or reproduction issue.
