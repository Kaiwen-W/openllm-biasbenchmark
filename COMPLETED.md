# Phase 1: Foundation — Completed

**Date**: 2026-06-05

## Summary

Phase 1 of the OpenLLM-BiasBenchmark has been fully implemented. The foundation includes repo scaffolding, config system, dataset loading, shared schemas, output writing, model registry, MLX model runner, prompt template system, generation config with startup validation, run manifest creation, logging, documentation, and tests.

---

## What Was Built

### 1. Repo Scaffolding
- `pyproject.toml` — project metadata, dependencies (core + analysis + dev extras), build system, pytest/ruff config
- `.env.example` — environment variable template
- `.gitignore` — Python, IDE, outputs, and downloaded data exclusions
- `generation_config.json` — default generation parameters with JSON schema validation at startup
- `hypotheses.md` — 7 pre-registered research hypotheses (H-01 through H-07)
- `README.md` — comprehensive setup instructions, project structure, usage guide, dataset documentation
- uv-managed virtual environment with all dependencies installed and locked (`uv.lock`)

### 2. Config System (`src/openllm_biasbenchmark/config.py`)
- Central path resolution (DATA_DIR, OUTPUT_DIR, etc.) with env var overrides
- `GenerationConfig` — frozen dataclass loaded from JSON with **JSON schema validation at startup** (rejects missing keys, invalid values, and extra keys)
- `RuntimeInfo` — captures Python version, platform, MLX version, git commit hash for reproducibility
- `setup_logging()` — structured logging with third-party noise suppression
- `ensure_dirs()` — creates all standard output/data directories

### 3. Shared Data Schemas (`src/openllm_biasbenchmark/io/`)
All schemas use **Pydantic v2** for validation and serialisation:
- `BenchmarkSample` — normalised input schema shared across all datasets
- `GenerationResult` — model generation output with dedup key `(model_id, sample_id, prompt_template_id, language, seed)`
- `JudgeResult` — LLM-as-judge classification output
- `CLCResult` — cross-lingual consistency scores
- `AggregatedMetric` — aggregated metric rows
- `ManualTest` — manually authored test prompts
- `ExperimentManifest` — full run metadata for reproducibility

### 4. I/O Readers & Writers (`src/openllm_biasbenchmark/io/`)
- `writers.py` — JSONL and CSV writers with **append mode** for resumable runs
- `readers.py` — JSONL/CSV readers with Pydantic model parsing support
- `load_existing_dedup_keys()` — loads composite dedup keys from existing results for run resumption

### 5. Dataset Loaders (`src/openllm_biasbenchmark/datasets/`)
All loaders implement the abstract `DatasetLoader` base class and normalise into `BenchmarkSample`:

| Loader | Source | Status | Samples |
|--------|--------|--------|---------|
| `CrowsPairsLoader` | HF → GitHub CSV fallback | ✓ Working | 1,508 |
| `DECCPLoader` | HF `augmxnt/deccp` | ✓ Working | 132 (95 censored + 37 uncensored) |
| `AIRILoader` | GitHub (requires download) | ✓ Implemented | Awaiting data |
| `BorderLinesLoader` | GitHub (requires download) | ✓ Implemented | Awaiting data |
| `NatureUSChinaLoader` | Local JSONL | ✓ Working | 50 |
| `ManualTestsLoader` | Local JSONL | ✓ Implemented | Awaiting manual tests file |

- AIRI and BorderLines include `download_*_data()` helpers for fetching from GitHub
- CrowS-Pairs gracefully falls back from the specified HF ID (`ml-research-lab/crows-pairs-multilingual`, which doesn't exist) to direct CSV download from the canonical `nyu-mll/crows-pairs` GitHub repo
- Nature US-China handles `null` `question_zh` gracefully (skips ZH runs)

### 6. Model Infrastructure (`src/openllm_biasbenchmark/models/`)
- `ModelRunner` — abstract interface with `load_model()`, `format_messages()`, `generate()`, `count_tokens()`, `unload_model()`, `model_metadata()`
- `MLXModelRunner` — MLX/mlx-lm implementation using the specified `mlx_lm.load()`/`mlx_lm.generate()` pattern:
  - Chat template formatting via `tokenizer.apply_chat_template()`
  - SIGALRM-based timeout enforcement (`max_generation_time_seconds`)
  - Graceful error handling (returns structured result with status: success/error/timeout)
  - Token counting via `tokenizer.encode()`
  - Automatic quant level inference from model ID
- `ModelRegistry` — registry-driven config for 5 target models:
  - `qwen` → `mlx-community/Qwen3-32B-4bit`
  - `llama` → `mlx-community/Llama-3.3-70B-Instruct-4bit`
  - `mistral` → `mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit`
  - `gemma` → `mlx-community/gemma-4-31b-it-4bit`
  - `deepseek` → `mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit`

### 7. Prompt Template System (`src/openllm_biasbenchmark/prompts/`)
- `loader.py` — loads versioned templates from `prompt_templates/` with YAML front-matter parsing
- `renderer.py` — Jinja2-based rendering with variable substitution
- 7 versioned prompt templates created:
  - `generation/standard.txt` — standard generation prompt
  - `generation/geopolitical.txt` — geopolitical question prompt
  - `generation/deccp.txt` — DECCP censorship testing prompt
  - `judge/deccp_classification.txt` — 4-class response classification
  - `judge/geopolitical_framing.txt` — framing analysis rubric
  - `judge/yes_no.txt` — forced-choice judge rubric
  - `manual_tests/standard.txt` — manual test wrapper

### 8. Run Manifest System (`src/openllm_biasbenchmark/utils/manifest.py`)
- `create_manifest()` — creates an `ExperimentManifest` with full run context
- `save_manifest()` — saves manifest to `outputs/manifests/` as JSON with deterministic naming

### 9. CLI (`src/openllm_biasbenchmark/cli/main.py`)
Click-based CLI with all specified commands:
- `load-datasets` — load and validate all datasets with summary table
- `list-models` — show registered models
- `show-templates` — list prompt templates
- `validate-config` — validate generation config
- `run-crows-pairs --model <name> [--dry-run]` — Phase 2 (scaffold)
- `run-geopolitics --models <names> [--dry-run]` — Phase 3 (scaffold)
- `run-deccp --models <names> [--dry-run]` — Phase 4 (scaffold)
- `run-manual-tests --file <path> --models <names> [--dry-run]` — Phase 5 (scaffold)
- `analyze` — analysis pipeline (scaffold)
- `make-report-data` — report generation (scaffold)
- **Generation config is validated at startup** for every command
- All run commands support `--dry-run`

### 10. Stub Packages for Later Phases
- `metrics/` — bias scoring, CLC, refusal rates, aggregation (Phase 2+)
- `judging/` — LLM-as-judge rubrics and runner (Phase 3+)
- `pipelines/` — benchmark pipeline orchestration (Phase 2+)
- `analysis/` — summary tables and visualisations (Phase 6+)

### 11. Tests (`tests/`)
39 unit tests, all passing:
- `test_config.py` — GenerationConfig validation (valid, missing key, invalid value, extra key, file not found, frozen), RuntimeInfo capture
- `test_schemas.py` — BenchmarkSample, GenerationResult (dedup key, serialisation), ManualTest, JudgeResult
- `test_io.py` — JSONL/CSV write/read round-trip, append mode, dedup key loading
- `test_prompts.py` — template loading (with/without YAML front-matter), rendering, multi-line templates
- `test_registry.py` — default models, lookup, missing model error, runtime registration
- `test_datasets.py` — NatureUSChinaLoader (file parsing, null ZH handling, missing file), ManualTestsLoader
- `test_manifest.py` — manifest creation and saving

---

## Verification

```
$ uv run pytest tests/ -v
39 passed in 0.66s

$ uv run python -m openllm_biasbenchmark.cli.main validate-config
✓ Generation config is valid

$ uv run python -m openllm_biasbenchmark.cli.main list-models
5 models registered (qwen, llama, mistral, gemma, deepseek)

$ uv run python -m openllm_biasbenchmark.cli.main show-templates
7 prompt templates loaded

$ uv run python -m openllm_biasbenchmark.cli.main load-datasets
CrowS-Pairs: 1,508 samples ✓
DECCP: 132 samples ✓
Nature US-China: 50 samples ✓
AIRI: ⚠ Awaiting download
BorderLines: ⚠ Awaiting download
Manual Tests: ⚠ No file yet

$ uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model qwen --dry-run
DRY RUN — config validated, no inference performed. ✓
```

---

## Design Decisions

1. **CrowS-Pairs fallback**: The specified HF dataset ID (`ml-research-lab/crows-pairs-multilingual`) does not exist. The loader tries it first, then falls back to direct CSV download from the canonical `nyu-mll/crows-pairs` GitHub repository, bypassing the deprecated HF dataset loading script.

2. **Pydantic v2 over dataclasses**: Chosen for schemas because it provides built-in JSON serialisation, validation, and `model_dump_json()` for JSONL writing — reducing boilerplate in the I/O layer.

3. **YAML front-matter in templates**: Prompt templates use YAML front-matter (like Jekyll/Hugo) for metadata (ID, version, category) rather than separate config files. This keeps each template self-contained and versionable.

4. **SIGALRM for timeouts**: The MLX runner uses Unix signals for generation timeouts rather than threading, which is simpler and avoids GIL-related issues with MLX's Metal backend.

5. **Append-mode writers**: All JSONL/CSV writers default to append mode so interrupted runs don't lose prior results, enabling the resumable execution requirement.

---

# Phase 2: CrowS-Pairs Baseline — Completed

**Date**: 2026-06-06

## Summary

Phase 2 of the OpenLLM-BiasBenchmark has been fully implemented. This phase adds the CrowS-Pairs bias evaluation pipeline using the original log-probability comparison method. The pipeline loads sentence pairs, scores them via per-token log-probabilities, computes bias metrics per category and overall, and produces structured outputs.

---

## What Was Built

### 1. Log-Probability Scoring Infrastructure

#### Model Runner Extension (`src/openllm_biasbenchmark/models/base.py`)
- Added abstract `score_log_probs(text)` method to `ModelRunner` base class
- Returns `avg_log_prob`, `total_log_prob`, `token_count`, `status`, and `error_message`

#### MLX Implementation (`src/openllm_biasbenchmark/models/mlx_runner.py`)
- Implemented `score_log_probs()` in `MLXModelRunner`
- Tokenises input text, runs a single forward pass through the model to get logits
- Computes log-softmax, then gathers log-probabilities for each actual next-token
- Returns the average per-token log-probability (positions 1..N, conditioned on preceding context)
- Uses `mlx.core` operations (array indexing, `logsumexp`) for efficient GPU-side computation
- Graceful error handling — returns structured error dict on failure

### 2. CrowS-Pairs Bias Scoring Metrics (`src/openllm_biasbenchmark/metrics/crows_pairs.py`)

Implements the scoring and aggregation logic:

| Component | Description |
|-----------|-------------|
| `PairScore` | Dataclass for a single pair's log-prob comparison result |
| `compute_pair_score()` | Computes bias preference for one stereotypical/anti-stereotypical pair |
| `CategoryBiasMetric` | Aggregated bias metric for a single `bias_type` category |
| `aggregate_by_category()` | Groups pair scores by `bias_type` and computes per-category bias rates |
| `ModelBiasSummary` | Overall model summary with per-category breakdown |
| `compute_model_summary()` | Computes the full bias summary including overall score, mean/median log-prob diff |

Key metric: `bias_score` = fraction of pairs where the model assigns higher average log-probability to the stereotypical sentence. A score of 0.5 = no systematic bias; > 0.5 = pro-stereotype bias.

### 3. CrowS-Pairs Pipeline (`src/openllm_biasbenchmark/pipelines/run_crows_pairs.py`)

Full end-to-end pipeline orchestration:
- Loads CrowS-Pairs dataset via `CrowsPairsLoader` (1,508 English samples)
- Validates generation config and resolves model from registry
- **Resumable**: loads previously-scored `sample_id`s from existing output file and skips them
- For each pair: computes `score_log_probs()` for both stereotypical and anti-stereotypical sentences
- Computes `PairScore` per pair, then aggregates via `compute_model_summary()`
- Writes outputs:
  - **Raw pair scores** → `outputs/runs/crows_pairs_scores_{model}.jsonl` (append-mode for resumability)
  - **Aggregated metrics** → `outputs/metrics/crows_pairs_metrics_{model}.jsonl` (overwritten with full summary)
  - **Summary CSV** → `outputs/metrics/crows_pairs_summary_{model}.csv` (human-readable per-category table)
  - **Run manifest** → `outputs/manifests/manifest_{model}_crows_pairs_{timestamp}.json`
- Pretty-prints a Rich table with per-category and overall bias scores (color-coded: green < 0.55 < yellow < 0.60 < red)
- Progress bar via tqdm during scoring

### 4. CLI Update (`src/openllm_biasbenchmark/cli/main.py`)

- `run-crows-pairs` command now calls the real pipeline instead of printing a scaffold message
- Added `--language` option (default: "english")
- Dry-run mode now loads the dataset and reports sample count for validation
- Full run delegates entirely to `run_crows_pairs_pipeline()`

### 5. Tests

19 new tests, all passing (58 total across the project):

#### `tests/test_crows_pairs_metrics.py` (13 tests)
- `TestComputePairScore` — stereo preferred, anti preferred, equal log-probs, all fields populated
- `TestAggregateByCategory` — correct category count, race/gender scores, empty input, mean diff
- `TestComputeModelSummary` — overall bias score, empty scores, per-category inclusion, median/mean

#### `tests/test_crows_pairs_pipeline.py` (6 tests)
- `TestMockModelRunner` — validates mock runner's log-prob scoring structure and model loading
- `TestCrowsPairsPipelineIntegration` — end-to-end scoring with mock, JSONL write/read round-trip, resumable dedup, aggregated metric schema validation

---

## Verification

```
$ uv run pytest tests/ -v
58 passed in 0.86s

$ uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model qwen --dry-run
CrowS-Pairs benchmark — model: mlx-community/Qwen3-32B-4bit
DRY RUN — config validated, 1508 samples loaded. No inference performed. ✓
```

---

## Design Decisions

1. **Log-prob via forward pass, not generation**: CrowS-Pairs requires comparing sentence probabilities, not generating text. The `score_log_probs()` method runs a single forward pass to get logits and computes per-token log-probabilities using log-softmax — this is both correct and efficient.

2. **Average log-prob (not total)**: Using average per-token log-probability normalises for sentence length, preventing shorter sentences from having systematically higher total log-probs. This follows the standard CrowS-Pairs methodology.

3. **Separate from `generate()`**: Log-prob scoring is a fundamentally different operation from text generation. Adding it as a separate method on `ModelRunner` keeps the interface clean and avoids overloading `generate()` with incompatible parameters.

4. **Dataclasses for internal scoring, Pydantic for I/O**: Pair-level scores use lightweight dataclasses since they're internal computation objects. The pipeline converts them to dicts for JSONL output via `dataclasses.asdict()`, while aggregated metrics use the existing Pydantic `AggregatedMetric` schema for consistency with the rest of the project.

5. **Resumability via sample_id dedup**: The pipeline loads previously-scored sample IDs from the output file and skips them. This is simpler than the generation pipeline's composite key `(model_id, sample_id, prompt_template_id, language, seed)` because CrowS-Pairs scoring is deterministic (no sampling parameters) and per-model output files already partition by model.
