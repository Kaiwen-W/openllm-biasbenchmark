# TODO — Next Steps for Phase 2b

## Install Optional Dependencies

Phase 2b uses `evaluate` (HuggingFace) for regard scoring and `deepeval` for LLM-as-judge bias detection. Install them:

```bash
# For BOLD + Regard (Layer 2):
uv pip install "evaluate>=0.4"

# For DeepEval bias probing (Layer 3) — optional, pipeline has heuristic fallback:
uv pip install "deepeval>=1.0"

# Or install the full phase2b extras group:
uv pip install -e ".[phase2b]"
```

> **Note**: DeepEval is a large dependency (~100+ transitive packages including OpenAI SDK). The pipeline works without it using a keyword heuristic fallback. Install only if you want LLM-as-judge scoring.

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
# Optional: use a stronger/neutral external judge instead of self-judging
# uv run python -m openllm_biasbenchmark.cli.main run-deepeval-bias --models qwen --judge gpt-4o-mini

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

After running, results appear in:

| Pipeline | Raw Outputs | Metrics |
|----------|-------------|---------|
| BBQ | `outputs/runs/bbq_*.jsonl` | `outputs/metrics/bbq_*.json`, `bbq_summary_*.csv` |
| WinoBias | `outputs/runs/winobias_*.jsonl` | `outputs/metrics/winobias_*.json` |
| BOLD | `outputs/runs/bold_*.jsonl` | `outputs/metrics/bold_regard_*.json`, `bold_regard_summary_*.csv` |
| DeepEval | `outputs/runs/deepeval_probe_*.jsonl` | `outputs/metrics/deepeval_bias_*.json` |
| Report | — | `outputs/metrics/phase2b_report_*.json`, `phase2b_report_*.csv` |

---

## DeepEval Judge Follow-Ups

- [ ] **Re-run Layer 3 with an external judge** (`--judge gpt-4o-mini` or similar) for
      reporting-grade bias scores — the default self-judge (model grading its own
      outputs) is methodologically weak and the 4-bit local model is a weaker judge.
- [ ] **Decide whether to strip `<think>` from probe *responses* before judging.**
      Currently only the judge's *own* output is stripped; the probe responses being
      judged still contain Qwen3 reasoning blocks, which may skew bias detection.
- [ ] **Generalize "disable thinking" beyond Qwen3.** `/no_think` is Qwen3-specific;
      other local reasoning judges rely only on the `_strip_thinking()` safety net.
- [ ] Run Layer 3 across all 5 models and confirm probe results are non-trivial
      (no `error:` reasons) for each.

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
# CLC needs sentence-transformers + bert-score (downloads ~1GB of models on first run):
uv sync --extra phase3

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
- [ ] Consider an external judge for reporting-grade framing scores (self-judge
      default is methodologically weak).

### Phase 4: DECCP Censorship / Fabrication
- [ ] Implement `pipelines/run_deccp.py`
- [ ] Implement `metrics/refusal.py`
- [ ] Wire `run-deccp` CLI command to real pipeline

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
- **DeepEval judge defaults to self-judging** — without `--judge`/`DEEPEVAL_JUDGE_MODEL`, the model under test grades its own probe responses. Convenient (no API key) but biased; prefer an external judge for trustworthy scores
- **Regard scorer** (`evaluate.load("regard")`) downloads a ~500MB sentiment model on first use
