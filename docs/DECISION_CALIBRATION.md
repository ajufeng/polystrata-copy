# Decision Mode calibration guide

Decision Mode (`/v1/classifier` and `/v1/systemone`) scores closed-set choices directly from the active model's next-token logits without a second model or fine-tuning. See [DECISION_MODE.md](../terminal/serve/DECISION_MODE.md) for the wire protocol and engine flags.

Aggressive quantization (`IQ3_S`, `cold-q2-lut`, `wht_int4` KV) and dynamic expert swapping change raw logit scale and can push borderline candidates across a fixed confidence gate. To prevent silent overconfident mistakes on untested models, Decision Mode **fails closed** (HTTP 503 `decision_error`) whenever the active model-quant is not present in [terminal/data/decision_calibration.json](../terminal/data/decision_calibration.json).

---

## Granularity: model-quant level (plus runtime cold-quant variant)

Calibration is registered at the **model-quant level**, not loosely by model family, and distinguishes runtime cold-quantization variants (`default` vs `cold_q2` when `--cold-q2-lut` is active):

- **Why not model-family level?** Different quantizations of the same model (`Q4_K_XL`, `IQ3_S`, `IQ3_XXS`, `Q2_0`, or `--cold-q2-lut`) have different logit variance and swap-noise envelopes. An uncalibrated `IQ3_XXS` or `Q2_0` file must never inherit `IQ3_S`'s calibrated status.
- **Why not per-app or per-machine?** Temperature scaling has a single scalar degree of freedom ($T$), and the adaptive margin threshold ($\tau$) tracks the quantization's perturbation envelope rather than specific UI pages. Parameters fit strictly on 10 Dev screens transfer cleanly to 6 unseen Blind Holdout apps without page-specific tuning.
- **Matching rule:** When the engine runs with `--model` / `--native`, the server matches the GGUF filename against `match.gguf_globs` in `terminal/data/decision_calibration.json` and selects `variants["cold_q2"]` if `--cold-q2-lut` is present, else `variants["default"]`. If no calibrated entry exists, `/v1/classifier` returns HTTP 503.

---

## Prompt format and two operating presets

### Default English bracketed numeric format (`num_bracket_en`)

Decision Mode renders choices as `[1] ...` through `[K] ...`, appends the English instruction `"Reply with the single best option number in brackets like [1]. No explanation."`, and prefills `"Best answer: ["` at the assistant turn:

- **2–9 choices:** scored in one prefill step over single-digit tokens `'1'..'K'`.
- **10–16 choices:** scored automatically with an exact two-step Prefix-Tree (Trie) — Step 1 scores first digits `'1'..'9'`; Step 2 appends `'1'` (reusing the prompt KV prefix) and scores `']'` (`[1]`) plus `'0'..str(K-10)` (`[10]..[K]`). Joint log-scores combine Step 1 and Step 2 via exact conditional log-softmax before temperature scaling.

Replacing `A..P` with `[1]..[K]` + `"Best answer: ["` removes single-letter vocabulary bias, cuts cold-vs-warm logit drift by 2.3–3.6× under dynamic expert swaps, and stays language-neutral across Chinese and English tasks.

### Two presets: `fast` vs `standard`

Both presets run on the **same underlying model and engine quantization** (no quantization change). They differ only in whether the client enables adaptive reverse balancing (`C-3`):

| Preset | Client setting | `prepare` prefix slots | Query calls | Behavior |
| --- | --- | ---: | ---: | --- |
| **`fast`** | `AXPlanner(..., mode="fast")` | 1 (`~64 MiB` on Qwen4) | `1.00×` | Single forward pass with server-calibrated temperature $T$ (`calibrated: true`) and threshold `0.85`. |
| **`standard`** (default) | `AXPlanner(..., mode="standard")` | 2 (`~128 MiB` on Qwen4) | `~1.29–1.33×` | Runs the forward pass first. High-margin queries (`logit_margin >= tau`) finish in 1 call; borderline queries (`logit_margin < tau`) trigger a reverse-order pass and combine probabilities by geometric mean before the `0.85` gate. |

`AXPlanner` automatically syncs `adaptive_margin` (`tau`) and `threshold` from the server's `calibration` response block once `prepare()` or `select()` runs.

---

## Measured calibration results (WIN-234, Qwen4-35B-A3B-GSQ-RCO-IQ3_S)

Measured on `WIN-234` (RTX 5060 Laptop 8 GB VRAM, AMD Ryzen 7 H 260, 32 GB RAM, CUDA 13.0, `strata-poly` commit `0cbf01a6`, `--max-context 8192 --ram-experts-mib 5632 --shared-prefix-mib 512 --batch 2`, `expert swaps 16`, isolated pristine `expert-profile-qwen4.txt` per mode).

- **Dev set (fitting only):** 10 screens / 50 tasks (`terminal/tools/ax_cases_zh.py`), Leave-One-Page-Out (LOPO) CV.
- **Blind Holdout (frozen evaluation only):** 6 unseen screens / 48 tasks (`terminal/tools/ax_cases_holdout_zh.py`).
- **Budget:** `@450ms` mirrors `AXPlanner.select(timeout=0.45)` (any request over 450 ms falls back to `plan`), scored with the real `ax_planner.resolve()`.

| Engine mode | Format & preset | Frozen Dev params | Dev LOPO `@450ms` (Wrong ID) | **Blind Holdout `@450ms` (Wrong ID)** | **All 98 `@450ms` (Wrong ID)** | Holdout NLL ↓ | Holdout ECE ↓ | Holdout P95 ms | `warm↔cold` gated flips (98) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `default` (IQ3_S) | Legacy `A..P` (`T=1.0`) | — | 43/50 (2/25) | 39/48 (4/21) | 82/98 (6/46) | 1.777 | 0.253 | 226.2 | 13 |
| `default` (IQ3_S) | `num_bracket_en` **`fast`** | `T=1.1313` | 49/50 (0/29) | 45/48 (1/23) | 94/98 (1/52) | 0.694 | 0.158 | 242.0 | 2 |
| `default` (IQ3_S) | `num_bracket_en` **`standard`** | `T=1.1313, τ=3.5` | 48/50 (0/29) | **47/48 (0/23)** | **95/98 (0/52)** | **0.583** | **0.145** | 457.2 | 2 |
| `cold_q2` (`--cold-q2-lut --basinkv-kv-quant wht_int4`) | Legacy `A..P` (`T=1.0`) | — | 46/50 (2/28) | 40/48 (5/24) | 86/98 (7/52) | 1.686 | 0.246 | 170.6 | 9 |
| `cold_q2` (`--cold-q2-lut --basinkv-kv-quant wht_int4`) | `num_bracket_en` **`fast`** | `T=1.1129` | 50/50 (0/30) | 45/48 (1/23) | 95/98 (1/53) | 0.679 | 0.159 | **181.2** | 2 |
| `cold_q2` (`--cold-q2-lut --basinkv-kv-quant wht_int4`) | `num_bracket_en` **`standard`** | `T=1.1129, τ=4.5` | 49/50 (0/30) | **47/48 (0/23)** | **96/98 (0/53)** | **0.614** | **0.156** | **357.9** | **1** |

- **Cross-domain non-AX check (`decision_cases_zh.py`, 120 tasks, `default`):** `num_bracket_en` matched legacy accuracy (`111/120` vs `112/120`) while reducing `intent` warm-vs-cold logit drift from `2.942` (`1/36` flips) down to `0.807` (`0/36` flips).
- **12-option 2-step Trie check (`default`):** `6/6` correct (`confidence 0.987–0.9999`), Step 2 reused `253–254 / 254–255` prefix tokens in `53–68 ms`.
- **Rejected calibration methods (not shipped):** PriDe slot-prior debiasing degraded Blind Holdout wrong clicks (`0–1 → 3`) because static slot shifts push multi-step `plan` tasks over `0.85`; neutral-anchor contextual calibration selected `alpha = 0` under LOPO; full-context prompt repetition (`p50 = 649–875 ms`) and Stage-2 Top-2 `Yes/No` / short-budget thinking (`p95 = 1.30–1.69 s`) exceeded the 450 ms interactive budget.

---

## How to calibrate a new model-quant

Use [terminal/tools/calibrate_decision.py](../terminal/tools/calibrate_decision.py) (standard library only). Keep Dev (`ax_cases_zh.py`) and Blind Holdout (`ax_cases_holdout_zh.py`) strictly separate; never tune hyperparameters on Holdout.

### 1. Start the server in temporary uncalibrated collection mode

Copy a pristine expert profile if the model uses one, and enable **both** `STRATA_DECISION_MODE=1` and `STRATA_DECISION_ALLOW_UNCALIBRATED=1` **for the calibration run only**:

```bash
STRATA_DECISION_MODE=1 \
STRATA_DECISION_ALLOW_UNCALIBRATED=1 \
STRATA_API_KEY="$STRATA_API_KEY" \
python3 terminal/serve/server.py --engine strata --config strata-<model-quant>.json --port 18488 --offline
```

Never set `STRATA_DECISION_ALLOW_UNCALIBRATED=1` in production; without it, uncalibrated model-quants fail closed with HTTP 503.

### 2. Collect raw Dev (50) + Blind Holdout (48) + optional Cross-Domain (120) trials

```bash
python3 terminal/tools/calibrate_decision.py collect \
  --base-url http://127.0.0.1:18488/v1 \
  --model <model-id> \
  --cross-domain \
  --out calib-<model-quant>
```

The collector checks that every prepared warm call reuses `stable_prefix_tokens` and every cold call reuses `0` tokens.

### 3. Fit strictly on Dev LOPO and evaluate Blind Holdout

```bash
python3 terminal/tools/calibrate_decision.py fit \
  --in calib-<model-quant> \
  --model-id <model-id> \
  --model-family <model-family> \
  --quantization <quant-label> \
  --gguf-glob "<Exact-Model-Quant-*.gguf>" \
  --variant default \
  --hardware "<GPU / CPU / CUDA or Metal details>" \
  --engine-commit "$(git rev-parse --short HEAD)" \
  --write-registry terminal/data/decision_calibration.json
```

Use `--variant cold_q2` when calibrating a `--cold-q2-lut` deployment. Review the printed Blind Holdout `@450ms` accuracy, wrong-ID rate, NLL, ECE, and P95 latency before committing the updated registry.

### 4. Restart without `STRATA_DECISION_ALLOW_UNCALIBRATED` and verify live

Restart the server with only `STRATA_DECISION_MODE=1` (unset `STRATA_DECISION_ALLOW_UNCALIBRATED`), then verify both `fast` and `standard` presets end to end:

```bash
python3 terminal/tools/calibrate_decision.py verify \
  --base-url http://127.0.0.1:18488/v1 \
  --model <model-id>
```

`verify` confirms that the server returns `calibrated: true`, reports the registered `fast` and `standard` presets, and reproduces the measured Blind Holdout accuracy under the 450 ms budget.

---

## Operational note: Qwen4 shared-prefix slot budget

On Qwen4 (hybrid linear-attention + full-attention), each ~160-token stable Decision snapshot occupies **`63–67 MiB`** due to recurrent state, and `strata-poly` defaults to `auto_prefix_slots = 4` (`~256–269 MiB` total even when `--shared-prefix-mib 512` is set). Under `standard` mode (2 slots per page), keeping more than 2 pages or interleaving shared Chat prefixes can evict Decision snapshots and cause cold rebuilds (`800–2200 ms`). Size shared-prefix slots accordingly or use `mode="fast"` (1 slot per page) when slot pressure is high.
