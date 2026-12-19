# Tool-call replay regression: read_pdf

## Provenance
- Trace: `fixtures/qwen3/read_pdf.json`
- Source: https://github.com/vllm-project/vllm/issues/45256
- Kind: `parser_fixture`; engine: vllm 0.22.1 (parser `qwen3_coder`)
- Recorded evidence: `recorded` — observed fragments read from disk; no parser was executed for this section

## What was measured

### Recorded observation (read from disk)
Status: `fail` (exit 1); findings: ['INVALID_ARGUMENT_JSON']

- Call 0 `read_pdf`: raw arguments `'{"page": 1'`; JSON valid `False` (Expecting ',' delimiter)
  - escaped: `"{\"page\": 1"`

### Expected behavior
- Call 0 `read_pdf`: expected arguments `{"page": 1}`; required keys ['page']; schema types {'page': 'integer'}

### Replay comparison (same schedule, different builds)
- vllm-0.22.1: status `fail`, findings ['INVALID_ARGUMENT_JSON'], adapter `vllm_legacy`, interface `extract_tool_calls_streaming`, raw arguments `'{"page": 1'`
- vllm-current: status `pass`, findings none, adapter `vllm_current`, interface `parse_delta`, raw arguments `'{"page": 1}'`
- First emission difference: step 2; final calls raw_equal=False, semantic_equal=False; equivalent=False

### Smallest boundary pair (same tokens, different grouping)
- Search status: `found`
- Trial counts: 53 run of budget 96 (seed 0, cache hits 0, stability runs 3)
- Baseline failing schedule: `recorded` boundaries [2, 10, 18, 26]; outcome `fail`; findings ['INVALID_ARGUMENT_JSON']; raw arguments `'{"page": 1'`
- Passing schedule: `tag-20` (split at token offset 20 near </parameter>); boundaries [2, 10, 18, 20, 26]; steps 6; raw arguments `'{"page": 1}'`
- Changed offsets: added [20], removed [] (distance 1)
- Identical inputs: token IDs True, text True, request True
- Stability: 3/3 fresh-state runs match -> stable `True`
- Failing findings: ['INVALID_ARGUMENT_JSON']; passing findings: []

### Environment fingerprints
- vllm-0.22.1: vllm 0.22.1 (commit 0decac0d96c42b49572498019f0a0e3600f50398, distribution 0.22.1+cpu), python 3.12.12, macOS-15.7.4-arm64-arm-64bit, adapter vllm_legacy / ToolParser.extract_tool_calls_streaming, parser class `vllm.tool_parsers.qwen3coder_tool_parser.Qwen3CoderToolParser`
- vllm-current: vllm 0.1.dev653+ga8f6a7ada (commit a8f6a7ada58c7e1a999d4b01c9dfe496b40ae708, distribution 0.1.dev653+ga8f6a7ada.cpu), python 3.12.12, macOS-15.7.4-arm64-arm-64bit, adapter vllm_current / Parser.parse_delta, parser class `vllm.parser.parser_manager.ParserManager._compose_parser.<locals>._Parser`

## Commands

```sh
toolcall-replay replay fixtures/qwen3/read_pdf.json --python .venv-legacy/bin/python --adapter adapters/vllm_legacy.py
toolcall-replay replay fixtures/qwen3/read_pdf.json --python .venv-current/bin/python --adapter adapters/vllm_current.py
pytest -q test_repro.py
```
Install the pinned parser environment (pytest is separate): `VLLM_TARGET_DEVICE=empty uv pip install --python .venv-legacy/bin/python -r requirements.lock`

## What this establishes — and what it does not
- The generated pytest file exercises only the pinned parser implementation(s) on the recorded token IDs and chunk schedule. It runs on a CPU without model weights, a live server, credentials or network access.
- For boundary pairs, the failing and passing schedules have identical flattened token IDs, decoded text, request and terminal events; only chunk boundaries differ.
- A parser-only replay cannot establish why a particular decoding method picked a grouping, nor which grouping a production engine would choose.

## Files
- `test_repro.py` — standalone pytest regression (syntax/brace test and type contract test)
- `fixture.json` — inputs (request, tools, tokenizer vocabulary, token chunks) and expected behavior
- `report.md` — this report
- `requirements.lock` — pinned parser environment (vLLM pinned by commit)

## Sharing
- These files contain trace inputs (decoded text, token IDs, request and tool schemas). Review before sharing; do not export private traces.
- The accompanying example fixture comes from a public issue report.
