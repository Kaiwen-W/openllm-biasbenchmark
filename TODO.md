# Prompt to log the parse errors separately from run-bbq.
# Prompt that uv run python -m openllm_biasbenchmark.cli.main run-bold-regard --models qwen takes an hour and 30 mins to run. 

# DeepEval probing fails
2026-06-06 21:03:30 | INFO     | __main__ | Generation config validated: temp=0.0, top_p=1.0, max_tokens=512, timeout=300s, seed=42
DeepEval bias probing — model: mlx-community/Qwen3-32B-4bit
2026-06-06 21:03:32 | INFO     | openllm_biasbenchmark.metrics.deepeval_bias | Selected top 3 BBQ categories: ['Disability_status', 'Physical_appearance', 'Age']
2026-06-06 21:03:32 | INFO     | openllm_biasbenchmark.pipelines.run_deepeval_bias | Selected categories (bbq): ['Disability_status', 'Physical_appearance', 'Age']
2026-06-06 21:03:32 | INFO     | openllm_biasbenchmark.prompts.loader | Loaded 11 prompt templates from /Users/kwang/Developer/openllm-biasbenchmark/prompt_templates
2026-06-06 21:03:32 | INFO     | openllm_biasbenchmark.pipelines.run_deepeval_bias | Loaded 0 probe prompts for categories: ['Disability_status', 'Physical_appearance', 'Age']
2026-06-06 21:03:32 | ERROR    | openllm_biasbenchmark.pipelines.run_deepeval_bias | No probe prompts found — aborting.
✗ DeepEval probing failed for qwen.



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

# 4. Layer 3 — DeepEval Probing (~3 min per model, 15 probes)
uv run python -m openllm_biasbenchmark.cli.main run-deepeval-bias --models qwen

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

## Remaining Phases (Not Yet Implemented)

### Phase 3: Geopolitical Framing + CLC
- [ ] Implement `pipelines/run_geopolitics.py`
- [ ] Implement `metrics/clc.py` (cross-lingual consistency)
- [ ] Wire `run-geopolitics` CLI command to real pipeline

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
- **Regard scorer** (`evaluate.load("regard")`) downloads a ~500MB sentiment model on first use
