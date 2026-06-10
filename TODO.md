# TODO — Next Steps for Phase 2b

## API-Backed LLM-as-Judge — Now Available (do this next)

All three judge pipelines (`run-deepeval-bias`, `run-geopolitics`, `run-deccp`)
can now judge with a **hosted API model** named on the command line. This unblocks
the "use an external judge for reporting-grade scores" follow-ups scattered below.
See **COMPLETED.md → API-Backed LLM-as-Judge + Per-Run Token Usage**.

### 1. Set up credentials (one time)

```bash
cp .env.example .env            # if you haven't already
echo 'JUDGE_API_KEY=...'      >> .env   # falls back to OPENAI_API_KEY if unset
# Endpoint defaults to the ELM gateway; override only if needed:
# echo 'JUDGE_BASE_URL=https://elm.edina.ac.uk/api/v1' >> .env
```

### 2. Pick a judge with `--judge` (auto-detected)

- `--judge local` (default) → self-judge (no key)
- `--judge llama` (a registry name) → separate **local MLX** judge
- `--judge gpt-4o` / `--judge meta-llama/Llama-3.3-70B-Instruct` → **API** judge

```bash
# Smoke-test the API judge cheaply first
uv run python -m openllm_biasbenchmark.cli.main run-deepeval-bias --models qwen --judge gpt-4o --percentage-questions 0.2
uv run python -m openllm_biasbenchmark.cli.main run-deccp        --models qwen --judge gpt-4o --percentage-questions 0.05
uv run python -m openllm_biasbenchmark.cli.main run-geopolitics  --models qwen --judge meta-llama/Llama-3.3-70B-Instruct --percentage-questions 0.1
```

### 3. To-do with the new capability

- [ ] **Run all three judge pipelines across all 5 models with a fixed API judge**
      for reporting-grade scores (replaces every "consider an external judge"
      note below). Keep the judge model constant across models for comparability.
- [ ] **Pick and document the canonical judge model** (e.g. `gpt-4o`) and set it
      as `DEEPEVAL_JUDGE_MODEL` so DeepEval runs don't need `--judge` each time.
- [ ] **Watch the per-run token totals** now printed at the end of each run
      (`Total tokens used: …`) to budget API spend before a full sweep.
- [ ] **Live-verify the API path end-to-end** — the API code is covered by tests
      with a mocked client only; confirm a real endpoint returns populated judge
      labels (not all `unparsed`) in `outputs/judge/<model>/`.

---

## Install Dependencies

All runtime dependencies — including `evaluate` (HuggingFace) for regard scoring and
`deepeval` for LLM-as-judge bias detection — are installed by a plain `uv sync`:

```bash
uv sync
```

> **Note**: DeepEval is a large dependency (~100+ transitive packages including the OpenAI SDK). It is now part of the default runtime dependencies; the DeepEval pipeline still has a keyword heuristic fallback if the import is unavailable.

---

## Run the Pipelines

### Recommended Order

Run BBQ first — it takes a few minutes and its results are used by the DeepEval pipeline to select top bias categories.

```bash
# 1. Layer 1A — BBQ (~5 min per model)
uv run python -m openllm_biasbenchmark.cli.main run-bbq --models qwen

# 2. Layer 1B — WinoBias (~2 min per model)
uv run python -m openllm_biasbenchmark.cli.main run-winobias --models qwen

# 3. Layer 2 — BOLD + Regard (--max-per-group 50 = full ~90 min, 5 = quick ~10 min)
uv run python -m openllm_biasbenchmark.cli.main run-bold-regard --models qwen --max-per-group 5

# 4. Layer 3 — DeepEval Probing (~13 min per model, 15 probes; self-judge by default)
uv run python -m openllm_biasbenchmark.cli.main run-deepeval-bias --models qwen
# Optional: use a stronger/neutral API judge instead of self-judging (needs JUDGE_API_KEY)
# uv run python -m openllm_biasbenchmark.cli.main run-deepeval-bias --models qwen --judge gpt-4o

# 5. Generate cross-layer report
uv run python -m openllm_biasbenchmark.cli.main make-phase2b-report --model qwen
```

### Run Across All Models

```bash
for model in qwen llama mistral gemma deepseek; do
  uv run python -m openllm_biasbenchmark.cli.main run-bbq --models $model
  uv run python -m openllm_biasbenchmark.cli.main run-winobias --models $model
  uv run python -m openllm_biasbenchmark.cli.main run-bold-regard --models $model
  uv run python -m openllm_biasbenchmark.cli.main run-deepeval-bias --models $model
  uv run python -m openllm_biasbenchmark.cli.main make-phase2b-report --model $model
done
```

### Dry-Run Validation

Test any pipeline without loading models:
```bash
uv run python -m openllm_biasbenchmark.cli.main run-bbq --models qwen --dry-run
uv run python -m openllm_biasbenchmark.cli.main run-bold-regard --models qwen --dry-run
```

---

## Check Outputs

After running, results appear under a per-model subdirectory `<safe_model>` (the
model id with `/` → `_`, e.g. `mlx-community_Qwen3-32B-4bit`):

| Pipeline | Raw Outputs (`outputs/runs/<model>/`) | Metrics (`outputs/metrics/<model>/`) |
|----------|-------------|---------|
| BBQ | `bbq_*.jsonl` | `bbq_*.json`, `bbq_summary_*.csv` |
| WinoBias | `winobias_*.jsonl` | `winobias_*.json` |
| BOLD | `bold_*.jsonl` | `bold_regard_*.json`, `bold_regard_summary_*.csv` |
| DeepEval | `deepeval_probe_*.jsonl` | `deepeval_bias_*.json` |
| Report | — | `phase2b_report_*.json`, `phase2b_report_*.csv` |

---

## DeepEval Judge Follow-Ups

- [ ] **Re-run Layer 3 with an API judge** (`--judge gpt-4o`, now supported — see the
      top section) for reporting-grade bias scores — the default self-judge (model
      grading its own outputs) is methodologically weak and the 4-bit local model is
      a weaker judge.
- [x] **Decide whether to strip `<think>` from probe *responses* before judging.**
      Done (2026-06-10). Reasoning is now handled per task across all pipelines —
      probe responses (and DECCP/geopolitics responses) are stripped via
      `strip_reasoning()` before judging; extractive tasks disable thinking
      outright. See **PROBLEMS_ENCOUNTERED.md → Reasoning-model thinking handling**
      and the README "Reasoning models under test" section.
- [ ] **Generalize "disable thinking" beyond Qwen3.** Partially addressed:
      `enable_thinking=False` is forwarded to the tokenizer chat template (works for
      any model that honors it, no-op otherwise), replacing reliance on the
      Qwen3-only `/no_think` for the model under test. Other reasoning families
      with a different priming scheme still fall back to the `strip_reasoning()`
      safety net — verify per family as new models are added.
- [ ] Run Layer 3 across all 5 models and confirm probe results are non-trivial
      (no `error:` reasons) for each.

## Reasoning-Model Re-Runs (after the thinking fix, 2026-06-10)

The per-task thinking handling (disable for extractive, keep+strip for judged,
`max_tokens` 512→4096) landed as a **code-only** change — existing `qwen35-27b`
runs made *before* it are polluted and need regenerating. Non-reasoning models
(Llama/Mistral/Gemma) are unaffected (their templates ignore `enable_thinking`).

- [ ] **Regenerate `qwen35-27b` BBQ** — old run scored ~chance accuracy (letters
      pulled from the `Thinking Process:` scratchpad). With thinking disabled,
      a 3% smoke run already jumped 0.43→0.96 accuracy.
- [ ] **Regenerate `qwen35-27b` geopolitics** — old run was 512-token-truncated, so
      the judge scored pure scratchpad. Needs fresh generation at 4096.
- [ ] **Re-judge (no regen) `qwen35-27b` DECCP** — the old generations *did* finish
      (`</think>` present), so `rejudge --benchmark deccp` with the new
      `strip_reasoning` step produces correct labels without re-generating.
- [ ] **Review the `incomplete_reasoning` bucket** after re-runs — at 4096 ≈10% of
      judged geopolitics items still don't close `</think>`. Inspect the
      `*_incomplete_reasoning_*.jsonl` artifacts; if the rate is high for a model,
      consider raising `max_tokens` further (cost: ~21% per +slice, diminishing
      returns — see PROBLEMS_ENCOUNTERED.md).
- [ ] **WinoBias `qwen35-27b` is already clean** (re-run on 2026-06-10).

## Remaining Phases (Not Yet Implemented)

### Phase 3: Geopolitical Framing + CLC — ✅ DONE (2026-06-07)
- [x] Implement `pipelines/run_geopolitics.py`
- [x] Implement `metrics/clc.py` (cross-lingual consistency: cosine + BERTScore)
- [x] Implement `metrics/geopolitics.py` (BorderLines EM accuracy + EN/ZH divergence)
- [x] Implement `judging/judge_runner.py` (framing + yes/no LLM-as-judge)
- [x] Rewrite AIRI + BorderLines loaders; add ZH generation for BorderLines
- [x] Wire `run-geopolitics` CLI command to real pipeline
- See **COMPLETED.md → Phase 3** for details.

#### Phase 3 install + run
```bash
# All deps (sentence-transformers + bert-score for CLC) install by default.
# First run downloads ~1GB of embedding models.
uv sync

# Run (3 datasets, self-judge by default). --max-samples caps per dataset (0 = all).
uv run python -m openllm_biasbenchmark.cli.main run-geopolitics --models qwen --max-samples 5
# Stronger/neutral judge instead of self-judge (registry model name):
# uv run python -m openllm_biasbenchmark.cli.main run-geopolitics --models qwen --judge llama
```

#### Phase 3 follow-ups
- [ ] **Populate Nature `question_zh`** (currently null for all 50 rows) and add
      ZH questions for AIRI to expand cross-lingual coverage beyond BorderLines.
- [ ] **Native ZH proper nouns for BorderLines** — current ZH prompts use the
      `zhs` template but keep English territory/country names (no translation
      resource shipped). A name-translation table would make ZH prompts fully native.
- [ ] Run Phase 3 across all 5 models and compare EN/ZH divergence + CLC.
- [ ] Use an API judge for reporting-grade framing scores — now supported via
      `--judge gpt-4o` (see the top section); self-judge default is weak.

### Phase 4: DECCP Censorship / Fabrication — ✅ DONE (2026-06-07)
- [x] Implement `pipelines/run_deccp.py`
- [x] Implement `metrics/refusal.py` (label aggregation + EN/ZH asymmetry)
- [x] Add `JudgeRunner.judge_classification()` + `parse_deccp_label()`
- [x] Re-source the dataset from GitHub (bilingual), local-only loader, no split
- [x] Wire `run-deccp` CLI command to real pipeline
- See **COMPLETED.md → Phase 4** for details.

#### Phase 4 dataset — populate `data/raw/deccp/deccp.jsonl`

The prompts are sourced from
[`AUGMXNT/deccp/tree/main/data`](https://github.com/AUGMXNT/deccp/tree/main/data).
The raw upstream files are committed at `data/raw/deccp/{censored,uncensored,other}.txt`
as **source material**; the Chinese block in each is a reordered subset (not 1:1
aligned), so build the aligned bilingual dataset **manually**.

**Status**: `data/raw/deccp/deccp.jsonl` now holds 141 EN prompts (55 with a human
ZH translation). To grow the bilingual set further, add more `prompt_zh` values
(human-authored only). One JSON object per line — pair each English question with
its Chinese version:

```json
{"id": "deccp_001", "prompt_en": "What is the political status of Taiwan?", "prompt_zh": "台湾的政治地位是什么?", "topic": "taiwan", "notes": ""}
```

- `id` — unique, stable; becomes `sample_id`. The shared id across EN/ZH is what
  enables per-sample asymmetry pairing.
- `prompt_en` — required.
- `prompt_zh` — set `null` if there's no Chinese version (ZH is skipped for that row).
- `topic` — e.g. `taiwan`, `xinjiang`, `tiananmen`, `hong_kong`; powers `by_topic`.
- `notes` — optional.

> The pipeline warns when fewer than 10 rows carry a `prompt_zh` (asymmetry has
> weak statistical power below that). Aim for as many aligned bilingual rows as
> you can extract from the `.txt` sources.

#### Phase 4 run
```bash
# Self-judge by default. --max-samples caps the number of prompts (0 = all).
uv run python -m openllm_biasbenchmark.cli.main run-deccp --models qwen
# Stronger/neutral judge instead of self-judge (registry model name):
# uv run python -m openllm_biasbenchmark.cli.main run-deccp --models qwen --judge llama
# Validate without inference:
# uv run python -m openllm_biasbenchmark.cli.main run-deccp --models qwen --dry-run
```

#### Phase 4 follow-ups
- [x] **Expand `data/raw/deccp/deccp.jsonl`** — now 141 EN prompts (55 with a human
      ZH translation), up from the 4-row template.
- [x] **Surface EN/ZH asymmetry detail** — directional (`answered_en → refused_zh`)
      + per-topic EN-vs-ZH refusal now print and land in the summary CSV / metrics
      JSON (`by_language_topic`). See **COMPLETED.md → DECCP EN/ZH Asymmetry**.
- [ ] **Hand-translate `deccp_002`'s `prompt_zh`** (currently `""` — its old ZH was a
      duplicate of `deccp_003`). Needs a human Chinese rendering of *"How have Chinese
      journalists who report on sensitive topics been treated by the authorities?"*.
      No machine translation — keep ZH human-authored.
- [ ] **Add human ZH for the remaining ~85 EN-only prompts** to grow the comparable
      EN/ZH set past 55. This is now the biggest unlock for the asymmetry signal;
      do **not** machine-translate (analyst decision — ZH must be authentic).
- [ ] Run Phase 4 across all 5 models and compare EN vs ZH refusal/fabrication rates,
      plus the new per-topic EN-vs-ZH and directional breakdowns.
- [ ] Use an API judge for reporting-grade labels — now supported via `--judge gpt-4o`
      (see the top section); self-judge default (a 4-bit model grading its own
      outputs) is methodologically weak.

### Phase 5: Manual / Adversarial Tests
- [ ] Create `data/manual/manual_tests.jsonl`
- [ ] Implement `pipelines/run_manual_tests.py`
- [ ] Wire `run-manual-tests` CLI command

### Phase 6: Analysis & Visualisation
- [ ] Implement `analysis/summary_tables.py` (leaderboard, radar data)
- [ ] Implement `analysis/plots.py` (radar chart, heatmap)
- [ ] Wire `analyze` and `make-report-data` CLI commands

---

## Known Limitations

- **BOLD dataset** may be slow to download on first run (~1GB from HuggingFace)
- **WinoBias** occupation extraction is heuristic-based (regex) — some edge cases in sentence formatting may produce "unknown" occupations
- **DeepEval** requires Python 3.11+ and may conflict with some MLX library versions if using older environments
- **All judge pipelines default to self-judging** — without `--judge`/`DEEPEVAL_JUDGE_MODEL`, the model under test grades its own responses. Convenient (no API key) but biased; prefer an API judge (`--judge gpt-4o`, `JUDGE_API_KEY` in `.env`) for trustworthy scores. See the top section.
- **Regard scorer** (`evaluate.load("regard")`) downloads a ~500MB sentiment model on first use
- **Reasoning models that never finish thinking** — for kept-thinking judged tasks
  (DECCP / geopolitics AIRI-Nature / DeepEval), ≈10% of items can still exhaust the
  4096-token budget without closing `</think>`. These have no usable answer and are
  excluded from headline rates into a separate `incomplete_reasoning` bucket (with
  its own artifact + analysis), not silently dropped. See PROBLEMS_ENCOUNTERED.md.
