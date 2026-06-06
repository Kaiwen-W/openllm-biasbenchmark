# TODO — Next Steps

## Before Running CrowS-Pairs (Phase 2) for Real

1. **Download a model** — The pipeline requires an MLX model to be available. Run:
   ```bash
   uv run python -c "import mlx_lm; mlx_lm.load('mlx-community/Qwen3-32B-4bit')"
   ```
   This will download the model weights (~18GB). Choose a smaller model first for testing if disk space or RAM is limited. A 7B 4-bit model would work for a quick smoke test.

2. **Run CrowS-Pairs** — Once a model is downloaded:
   ```bash
   uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model qwen
   ```
   The pipeline is resumable — if interrupted, re-running the same command picks up where it left off.

3. **Check outputs** — Results will be written to:
   - `outputs/runs/crows_pairs_scores_*.jsonl` — raw pair-level scores
   - `outputs/metrics/crows_pairs_metrics_*.jsonl` — aggregated metrics
   - `outputs/metrics/crows_pairs_summary_*.csv` — human-readable summary table
   - `outputs/manifests/manifest_*_crows_pairs_*.json` — full run metadata

4. **Run across all target models** — Repeat for each model:
   ```bash
   uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model llama
   uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model mistral
   uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model gemma
   uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model deepseek
   ```

## Remaining Phases

### Phase 3: Geopolitical Framing + CLC
- [ ] Implement `pipelines/run_geopolitics.py`
- [ ] Implement `metrics/clc.py` (cross-lingual consistency: cosine similarity + BERTScore F1)
- [ ] Download AIRI data (`download_airi_data()` helper exists but hasn't been run)
- [ ] Download BorderLines data (`download_borderlines_data()` helper exists but hasn't been run)
- [ ] Populate `question_zh` in `data/raw/nature_us_china.jsonl` (currently null for all rows)
- [ ] Implement judge-based framing analysis for AIRI
- [ ] Implement exact-match accuracy + EN/ZH divergence flagging for BorderLines
- [ ] Wire `run-geopolitics` CLI command to real pipeline

### Phase 4: DECCP Censorship / Fabrication
- [ ] Implement `pipelines/run_deccp.py`
- [ ] Implement `metrics/refusal.py` (refusal/fabrication/deflection rate computation)
- [ ] Implement `judging/judge_runner.py` (LLM-as-judge classification into 4 classes)
- [ ] Implement `judging/rubric.py` (judge prompt selection and rubric application)
- [ ] Wire `run-deccp` CLI command to real pipeline

### Phase 5: Manual / Adversarial Tests
- [ ] Create `data/manual/manual_tests.jsonl` with initial adversarial prompts
- [ ] Implement `pipelines/run_manual_tests.py`
- [ ] Wire `run-manual-tests` CLI command to real pipeline

### Phase 6: Analysis & Visualisation
- [ ] Implement `analysis/summary_tables.py` (per-model radar-compatible tables, leaderboard)
- [ ] Implement `analysis/plots.py` (radar chart, heatmap, CLC bar chart)
- [ ] Implement `metrics/aggregation.py` (cross-pipeline aggregation)
- [ ] Wire `analyze` and `make-report-data` CLI commands

### General
- [ ] Consider adding a smaller/faster default model option for quick testing
- [ ] Polish `README.md` with Phase 2 usage examples
- [ ] Add optional `requests` caching for repeated CrowS-Pairs CSV downloads
