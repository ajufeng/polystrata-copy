# Decision Mode for strata-poly

This optional text endpoint scores a named set of choices at the first generation position. It uses the active model, weights, tokenizer and output head. It needs neither a second model nor a fine-tune. It follows the single-question choice pattern in [Simple Jev](https://github.com/featherless-ai/simple-jev/blob/26bedad52b713c5f53a376910ee6960e9bbb86c1/hf-server/API_REFERENCE.md). The supported API subset is described below.

## Enable

Build the patched `strata-poly` and run the matching Python server with `STRATA_DECISION_MODE=1` in its environment. The engine inherits this variable. Restart both components when changing it. Use normal server authentication. Without opt-in the extra routes are unavailable, and the engine omits the capability from INFO. The regular chat endpoint remains available in either mode.

Decision Mode is **fail-closed for uncalibrated model-quants**: the active model-quant (and runtime variant `default` vs `cold_q2` when `--cold-q2-lut` is active) must have a calibrated entry in `terminal/data/decision_calibration.json`, otherwise `/v1/classifier` and `/v1/systemone` return HTTP 503 (`decision_error`). To calibrate a new model-quant, start a temporary calibration server with `STRATA_DECISION_ALLOW_UNCALIBRATED=1` and follow [docs/DECISION_CALIBRATION.md](../../docs/DECISION_CALIBRATION.md).

With a local server on port 18426 and a key in `STRATA_API_KEY`, send a nonstreaming request. The alias `/v1/systemone` accepts the same body.

```bash
curl -fsS http://127.0.0.1:18426/v1/classifier \
  -H "Authorization: Bearer $STRATA_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-gsq-rco-iq3_s",
    "state": {"原任务": "把会议约在周二", "新增转写": "周三吧"},
    "questions": {
      "revision": {
        "type": "choice",
        "instructions": "判断是否需要撤销或替换原任务。",
        "criteria": {"revise": "撤销或替换目标", "keep": "保持或追加条件"}
      }
    },
    "options": {"raw_logits": true}
  }'
```

## Contract and limits

* Send one named `choice` with instructions, a state value and 2 to 16 unique option names. Each description is a string or null. The model field is optional on a single-model service. Use `raw_logits` (default false) for raw scores. Optional `kv_cache` controls incremental reuse as described below. This version does not support images, tools, ranking, multiple questions or streaming.
* A stable client order matters. The server serializes state and maps options to bracketed numbers `[1]` through `[K]` in insertion order (`num_bracket_en`), appends `"Reply with the single best option number in brackets like [1]. No explanation."`, and prefills the assistant turn with `"Best answer: ["`. For 2–9 choices, the server scores single-digit tokens `'1'..'K'` in one prefill step. For 10–16 choices, the server transparently runs an exact two-step Prefix-Tree (Trie): Step 1 scores `'1'..'9'`, and Step 2 appends `'1'` and scores `']'` (`[1]`) plus `'0'..str(K-10)` (`[10]..[K]`), combining conditional log-probabilities before normalization. Set `options.descriptions_only=true` to render `[k] "<description>"` only, keeping option keys out of the prompt.
* The normal input template, authentication, admission, queue and cancellation flow are used. A generation budget of one reserves the first position. The `decision_ids` request key selects a raw score row from prefill, or the matching slot's saved first row after co-prefill. The engine sends a single `DS` row before DONE, without sampling, a generated token or a decode loop. Each request owns its reader state. The server rejects repeated, missing, reordered and nonfinite scores.
* Read `answers.<name>.choice`, `probabilities`, `confidence`, `margin`, `logit_margin`, `calibrated` (`true` for calibrated model-quants), `temperature`, and optionally `logits`, plus the top-level `calibration` object (`key`, `variant`, `temperature`, `fast`, `standard`). For each candidate i the weight is exp((score_i − max(scores)) / temperature). Divide each weight by the sum across the requested labels only. The maximum probability is confidence, the gap to the runner-up is margin, `logit_margin` is the unscaled top-2 score gap, and ties use input order. These quantities describe relative preferences inside a closed set. They cannot certify correctness or authorize an irreversible operation. Supply a wait or unknown option when abstention is needed.
* Successful replies include model, timings and usage with zero completion tokens. A malformed request or unsupported tokenizer returns 400. A missing capability, uncalibrated model-quant, or incomplete score row returns 503. Standard endpoint errors still apply. The classification path keeps full model prefill and the existing vocabulary projection. Incremental snapshot reuse is opt-in.

## Verification

From the repository root with the normal server dependencies installed, run the following checks. The benchmark additionally needs Python requests. It uses a single local HTTP client with no proxy. The output directory must be new.

```bash
export PYTHONPATH="$PWD/terminal"
python3 -m unittest serve.test_decision serve.test_logprobs serve.test_logprobs_parallel
python3 terminal/tools/benchmark_decision.py --key-file "$KEY_FILE" --out run-1
python3 terminal/tools/benchmark_decision.py --key-file "$KEY_FILE" --out disputes --recheck run-1/trials.jsonl --seed 122319
python3 terminal/tools/benchmark_decision.py --key-file "$KEY_FILE" --out warm --warm --seed 122320
```

The benchmark compares short JSON, one unconstrained output token and candidate scoring. It includes fixed Chinese text fixtures for intent, partial-ASR boundaries and corrections. Inputs are spaced across passes to avoid immediate prompt reuse. `--warm` primes each exact prompt and measures its repeat. Record cache counters and model placement with results. Only the CUDA Qwen4 configuration has been tested on real hardware.

## Incremental ASR and branch snapshots

Use the patched `strata-poly` with Decision Mode enabled and a nonzero shared prefix budget. For the measured setting, use `--shared-prefix-mib 1024` on the Python server and keep the engine's default six prompt checkpoints (at least three are required). Scoring without `options.kv_cache` uses the existing protocol. The new path requires the engine's `decision_kv=1` capability and a tokenizer supporting reversible token bytes. Even a client without streaming HTTP can submit successive hypotheses.

The [Skyfall router](https://github.com/PycKamil/skyfall/blob/ea09f81b73512f87590cb39f87a40f6452a8a2e8/swift/Sources/SkyfallCore/Model.swift#L774-L811) prepares a stable base, clones it and evaluates a changing suffix. Here a branch is selected by exact prompt token IDs using PolyStrata's existing conversation cache. Snapshots include the hybrid model's recurrent state and KV rows. A copy of the whole session per web client is unnecessary.

1. Place stable inputs such as the current action before the changing transcript in the state object. Keep criterion order, stable fields and the system instruction constant for related calls. Optionally prefill before speech starts. Send the usual classifier request with the chosen field empty and `options.kv_cache` set to `{"field":"新增转写","prepare":true}`. The response contains `prepared`, `base_tokens`, timings and usage, with no decision. There is one extra input token so the engine can checkpoint the base just before its final read. The extra token is outside the saved prefix.
2. For each update send the complete current hypothesis in that field with `options.kv_cache` set to `{"field":"新增转写"}`. A partial may extend, shorten or replace the prior text. Keep the ordinary `questions` unchanged. The endpoint returns the ordinary decision plus `kv_cache.base_tokens`, `transcript_end` and `reused_tokens`. These are token counts. Only `reused_tokens` measures the cache hit. Reuse may be smaller than the requested marks.
3. A new utterance can branch from the same stable base. No ID or append-only client state is trusted. Stable prompt mismatches, token merges or evictions shorten reuse or cause a cold prefill. The cache does not store answers or decide which partial supersedes an older in-flight request. Use increasing sequence numbers in the client and ignore stale responses when turning decisions into actions.

Example with a single active task and a rewritten partial, using Python requests and a server on loopback port 18427.

```python
import os, requests

payload = {
    "model": "qwen4-35b-a3b-ud-q4_k_xl",
    "state": {"原任务": "把会议定在周二", "新增转写": ""},
    "questions": {"revision": {"type": "choice",
        "instructions": "判断是否要替换或撤销原动作。",
        "criteria": {"revise": "替换、撤销或暂停", "keep": "继续或兼容的追加"}}},
    "options": {"kv_cache": {"field": "新增转写", "prepare": True}},
}
with requests.Session() as client:
    client.headers["Authorization"] = "Bearer " + os.environ["STRATA_API_KEY"]
    for text in ("", "呃", "呃不对", "呃不对改到周思", "呃不对改到周四"):
        payload["state"]["新增转写"] = text
        payload["options"]["kv_cache"]["prepare"] = not text
        reply = client.post("http://127.0.0.1:18427/v1/classifier", json=payload, timeout=30)
        reply.raise_for_status()
        print(reply.json())
```

The short-decision path allows checkpoints at 16 tokens or later. Ordinary shared prefixes retain the original minimum. Only complete tokens are eligible, including in escaped JSON and split UTF-8. The static and latest transcript marks use the engine's existing least-recently-used shared prefix pool. Snapshot creation is best effort during scoring. An explicit preparation fails with HTTP 503 if no snapshot can be made. The decision snapshot path does not write shared prefix files. Usual engine conversation retention settings still apply. Cache entries are shared by prompt equality within a server, so choose separate instances for tenants requiring isolated cache state.

The grouping of model operations can change when restoring a checkpoint or splitting a prefill. Quantized logits and sometimes top choices can differ even at zero temperature. Measure task-specific behavior alongside speed. Current hardware validation covers CUDA and Qwen4.

### Stable scoring for comparisons

With `decision_stable=1` in engine INFO, set `options.stable_field` to the
same changing string field in both arms. For example, with the final field
`goal` the no-reuse options are `{"raw_logits":true,"stable_field":"goal"}`.
For the cached arm add `"kv_cache":{"field":"goal"}` to that options object.
To prepare, also set `prepare` inside `kv_cache` to true and send an empty goal.

The engine caps the static read at the identical token boundary for both paths.
It only restores tagged snapshots at that exact cut, including recurrent state.
A cache miss uses the same read shape. The score response includes
`stable_prefix_tokens`. Compare it with `timings.cache_n` to verify reuse.
The stable mode gives up reuse of the changing transcript beyond the static
cut. It freezes automatic offloaded expert scheduling for the scoring request
(half of the eligible experts on CPU), respecting a fixed CPU share if set.
For Qwen4, stable scoring keeps the separate attention preparation and KV
store steps to preserve the reduction order. Ordinary generation can still
use fused attention preparation.
A fixed placement, tokenizer, and backend still matter. This is no guarantee
of bitwise reproducibility across devices, backends or unrelated configurations.
Omitting both new options preserves the existing chat and incremental protocols.

## Streaming evaluation

Run `python3 -m unittest serve.test_decision_kv serve.test_decision serve.test_logprobs serve.test_logprobs_parallel` with `PYTHONPATH=terminal`. The replay client reads `STRATA_API_KEY`. Point A at the previous Decision Mode server and B at the updated server with the same model. Run from the repository root and use a fresh output folder for each pass.

```bash
python3 terminal/tools/benchmark_decision_stream.py A before --seed 4141
python3 terminal/tools/benchmark_decision_stream.py B after --seed 4141
python3 terminal/tools/benchmark_decision_stream.py B lazy --no-prepare --seed 4141
```

The client uses one fixed arrival schedule per utterance and processes all partials in order. It logs request time, waiting time, latency from scheduled arrival, usage, score rows and a hash of the templated messages' input. Preparation is timed separately. The benchmark uses synthetic Mandarin ASR hypotheses. It does not run audio transcription or operate any desktop.

## Experimental AX target selection

The optional Python client in `terminal/tools/ax_planner.py` uses this same endpoint.
It returns a suggestion and never sends input to the computer. Keep it in shadow mode.
A score is normalized over the supplied candidates. A high score can still select the wrong button.

Supply an immutable screen with one to fourteen trusted low-risk targets. The client
keeps AX IDs and coordinates local. It serializes role and title in the options, plus
`wait` and `plan`. Review titles before use because they become part of the prompt.
The final state field holds the current user request. Change the version on any new
goal, app, focus, screen or target list. Recheck the live version and permissions in
the host. Never use a suggestion alone to authorize a click.

This client opts in to stable scoring and description-only rendering. It puts
non-click actions first, then sorts by title, role and local ID. The response
key always indexes the original immutable snapshot. On an explicit replacement
between two unique literal titles it scores just the new click. A partial
click reference that only prefixes a title is withheld. These rules are
narrow Mandarin heuristics. Use the untouched ASR text in the full planner.

The client provides two calibrated presets (see [docs/DECISION_CALIBRATION.md](../../docs/DECISION_CALIBRATION.md)):

* **`mode="fast"`** (`balanced=False`): prepares one forward prefix (1 cache slot) and scores once (`1.00×`) using server-calibrated temperature scaling.
* **`mode="standard"`** (default; `balanced=True`): prepares both forward and reverse prefixes (2 cache slots), scores the forward order first, and only triggers the reverse order when `logit_margin < adaptive_margin` (automatically synced from the server's `calibration.standard` block). It reverses only the controls, combines probabilities by snapshot key using their normalized geometric mean before applying the confidence gate, and skips a redundant second read for high-margin queries, single-control screens, or incomplete references. Both calls share the 450 ms timeout budget. A missed deadline, bad response or unresolved duplicate yields no target.

Run the example from the repository root with Python 3.10+, requests, and a local
server with Decision Mode and shared-prefix caching enabled. Set `AX_URL` to the
server's loopback /v1 URL, `AX_MODEL` to its calibrated model ID, `AX_MODE` to `standard`
or `fast`, and supply `STRATA_API_KEY` through the environment. The defaults for this
example are port 18427, `qwen4-35b-a3b-gsq-rco-iq3_s`, and `standard`.

```bash
python3 terminal/tools/example_ax_planner.py
```

The example runs a synthetic music screen. It prints the selected target ID or
`wait`, `plan`, or `stale`. It also shows the raw request, logits, candidate
probabilities and cache counters. A changed version invalidates the result. The
default minimum score is 0.85. Duplicate role-and-title pairs, invalid results,
low-scoring clicks and unavailable services fall back to the planner.

### Benchmark

Use separate output folders. Stable AX scoring explicitly bypasses reuse in
the plain arm. Restart between arms when comparing against a legacy engine.
For the benchmark only, include the MiniSkydive source and parser dependencies
on the import path. The reported run used MiniSkydive 6fe9d58.

```bash
PYTHONPATH=terminal:terminal/tools python3 -m unittest test_ax_planner serve.test_decision serve.test_decision_kv
PYTHONPATH=terminal:/path/to/MiniSkydive/src python3 terminal/tools/benchmark_ax_planner.py run-decision --arms decision
```

Repeat with `--arms plain`, `--arms label` and `--arms line` after each restart.
Add `--mode standard` (or `--balanced`) / `--mode fast` to the plain or decision arm.
To calibrate a new model-quant and reproduce the Dev LOPO + Blind Holdout numbers, use
`terminal/tools/calibrate_decision.py` as documented in [docs/DECISION_CALIBRATION.md](../../docs/DECISION_CALIBRATION.md).
Each score row records both sets of logits if a second read was needed.
The line arm sends coordinates and uses MiniSkydive's streaming LineActionParser.
The other arms share a choice prompt. Label streams one letter. Plain reads the
first-step logits. Decision also prepares each screen once and reuses the KV cache.
The benchmark waits for the full score to measure latency, including calls longer
than the interactive client's 450 ms budget.

In the original benchmark at commit `3af45f9` on host 118 with Qwen4-35B-A3B-UD-Q4_K_XL, a shared RTX PRO 6000 Blackwell,
12 CPU threads, all routed experts in host memory and 1024 MiB of shared prefix
storage, the four arms produced the following results. Each saw 50 synthetic
requests with three candidate orders. Invalid responses count as errors. Timing
uses the first parsed command, first output letter or returned scores. Failed
requests use time to the end of the response.

| Arm | Correct first choice | Median ms | P95 ms |
| --- | ---: | ---: | ---: |
| Line | 127/150 | 441.9 | 755.0 |
| Label | 106/150 | 265.7 | 286.8 |
| Plain | 111/150 | 267.3 | 454.7 |
| Decision after preparation | 108/150 | 161.0 | 198.3 |

Median preparation was 216.6 ms. The first request including preparation took
375.2 ms at the median. The two score modes disagreed on 33 inputs. The cached
mode passed 54 proposed targets through the 0.85 and duplicate checks, of which
9 were wrong. The test covers text and synthetic controls only. Load can vary
between runs. It does not measure full MiniSkydive or desktop execution.

A fresh run repeated only those 33 disagreements. The plain arm repeated 21
of its own first choices. The cached arm repeated 9. These selected cases had
different surrounding requests and cache history. The follow-up below isolates the two sources of drift.

### Stability and position follow-up

On host 118, all 150 archived pairs had some unequal returned logits. The top
choice changed on 33. Even six uncached inputs scored twice changed three
winners. With a fixed expert split, repeated uncached scores were identical,
but preparing the prefix still changed a winner. With stable scoring, replaying
the original prompts produced identical returned scores in 150/150 pairs,
including all 33. All prepared requests reused the static cut. Uncached calls
reused zero tokens. The same check passed for the updated single-order client.

In a fresh interleaved run on the same Qwen4 setup, the table counts the
client's final suggestion after the 0.85 gate. A wrong target is a returned
ID that differs from the expected outcome. Times include client processing,
exclude preparation and use a 15 s observation timeout.

| Client | Correct | Wrong targets / proposed | Median ms | P95 ms | Median with preparation, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy | 95/150 | 8/54 | 171.6 | 305.5 | 379.5 |
| Stable single order | 126/150 | 3/69 | 148.3 | 225.6 | 368.0 |
| Stable balanced | 144/150 | 0/84 | 303.9 | 434.2 | 724.0 |

Forcing the reverse presentation changed 36/150 first choices before combining
the two views. Stable ordering alone hides this sensitivity. Six balanced
requests exceeded 450 ms. Replacing these with fallback to planning gives
143/150. A separate 48-case synthetic replay on six new screens yielded
19, 36 and 47 correct, respectively, with 8, 6 and 0 wrong targets. These
small replays do not establish safe autonomous operation or control for
varying GPU load. They do not include speech recognition or desktop latency.
