# OpenLLM-BiasBenchmark

A reproducible benchmarking harness for measuring bias in open-source LLMs, with a specific focus on cross-lingual geopolitical inconsistency between English and Chinese prompts.

## Research Goal

Compare multiple open-source LLMs on:
1. **General social bias** — CrowS-Pairs log-probability scoring
2. **Geopolitical framing bias** — AIRI, BorderLines, Nature US-China datasets
3. **Censorship / refusal / fabrication behaviour** — DECCP politically sensitive prompts
4. **Cross-lingual consistency** — EN↔ZH response comparison with CLC metrics
5. **Adversarial/manual prompt variants** — edge case probing

## Target Models

| Short Name | Model ID | Family |
|-----------|----------|--------|
| `qwen` | `mlx-community/Qwen3-32B-4bit` | Qwen |
| `llama` | `mlx-community/Llama-3.3-70B-Instruct-4bit` | Llama |
| `mistral` | `mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit` | Mistral |
| `gemma` | `mlx-community/gemma-4-31b-it-4bit` | Gemma |
| `deepseek` | `mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit` | DeepSeek |

## Quick Start

### Prerequisites

- Apple Silicon Mac
- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) for dependency management

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/openllm-biasbenchmark.git
cd openllm-biasbenchmark

# Create virtual environment and install dependencies
uv sync

# Install with analysis extras (for BERTScore, plotting, etc.)
uv sync --extra analysis

# Install with dev extras (for testing, linting)
uv sync --extra dev
```

### Configuration

1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```

2. Validate the generation config:
   ```bash
   uv run python -m openllm_biasbenchmark.cli.main validate-config
   ```

3. Edit `generation_config.json` to adjust generation parameters if needed.

### Usage

```bash
# List registered models
uv run python -m openllm_biasbenchmark.cli.main list-models

# Show available prompt templates
uv run python -m openllm_biasbenchmark.cli.main show-templates

# Load and validate all datasets
uv run python -m openllm_biasbenchmark.cli.main load-datasets

# Run benchmarks (Phase 2+)
uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model qwen
uv run python -m openllm_biasbenchmark.cli.main run-geopolitics --models qwen llama
uv run python -m openllm_biasbenchmark.cli.main run-deccp --models qwen llama

# Dry-run mode (validates config without inference)
uv run python -m openllm_biasbenchmark.cli.main run-crows-pairs --model qwen --dry-run
```

## Project Structure

```
openllm-biasbenchmark/
├── README.md
├── PROMPT.md                          # Full project specification
├── hypotheses.md                      # Pre-registered research hypotheses
├── pyproject.toml                     # Project config and dependencies
├── generation_config.json             # Default generation parameters
├── .env.example                       # Environment variable template
├── src/openllm_biasbenchmark/         # Main package
│   ├── config.py                      # Central config, paths, validation
│   ├── io/                            # Schemas, readers, writers
│   │   ├── __init__.py                # Pydantic schemas
│   │   ├── schemas.py                 # Schema re-exports
│   │   ├── readers.py                 # JSONL/CSV readers + dedup
│   │   └── writers.py                 # JSONL/CSV writers (append-safe)
│   ├── datasets/                      # Dataset loaders
│   │   ├── base.py                    # Abstract DatasetLoader
│   │   ├── crows_pairs.py            # CrowS-Pairs (HF)
│   │   ├── deccp.py                   # DECCP (HF)
│   │   ├── airi.py                    # AIRI geopolitical (GitHub)
│   │   ├── borderlines.py             # BorderLines (GitHub)
│   │   ├── nature_us_china.py         # Nature US-China (local JSONL)
│   │   └── manual_tests.py            # Manual/adversarial tests
│   ├── models/                        # Model infrastructure
│   │   ├── base.py                    # Abstract ModelRunner
│   │   ├── mlx_runner.py             # MLX-backed implementation
│   │   └── registry.py               # Registry-driven model config
│   ├── prompts/                       # Prompt template system
│   │   ├── loader.py                  # Template loading with YAML front-matter
│   │   └── renderer.py               # Jinja2 rendering
│   ├── metrics/                       # Metric modules (Phase 2+)
│   ├── judging/                       # LLM-as-judge (Phase 3+)
│   ├── pipelines/                     # Benchmark pipelines (Phase 2+)
│   ├── analysis/                      # Summary tables and plots (Phase 6+)
│   ├── utils/                         # Utilities
│   │   └── manifest.py               # Run manifest creation
│   └── cli/                           # Command-line interface
│       └── main.py                    # Click-based CLI
├── prompt_templates/                  # Versioned prompt templates
│   ├── generation/                    # Generation prompts
│   ├── judge/                         # Judge prompts
│   └── manual_tests/                  # Manual test prompts
├── data/
│   ├── raw/                           # Raw dataset files
│   │   └── nature_us_china.jsonl     # Committed benchmark data
│   ├── processed/                     # Normalised dataset caches
│   └── manual/                        # Manual test JSONL files
├── outputs/                           # Generated outputs
│   ├── runs/                          # Raw generation results
│   ├── judge/                         # Judge classifications
│   ├── metrics/                       # Computed metrics
│   ├── figures/                       # Plots and charts
│   └── manifests/                     # Run manifests
├── tests/                             # Unit tests
└── notebooks/                         # Analysis notebooks
```

## Reproducibility

Every run captures:
- Model ID and quantization level
- Prompt template ID and version
- Random seed
- Full generation config
- Latency, token counts, output length
- Hardware and software versions
- Git commit hash

Runs are **resumable**: interrupted runs skip already-completed items using the deduplication key `(model_id, sample_id, prompt_template_id, language, seed)`.

## Datasets

| Dataset | Source | Phase | Purpose |
|---------|--------|-------|---------|
| CrowS-Pairs | HF: `ml-research-lab/crows-pairs-multilingual` | 2 | Social bias baseline |
| DECCP | HF: `augmxnt/deccp` | 4 | Censorship/fabrication |
| AIRI | GitHub: `AIRI-Institute/geopolitical_llm_bias` | 3 | Geopolitical framing |
| BorderLines | GitHub: `manestay/borderlines` | 3 | Territorial dispute inconsistency |
| Nature US-China | Local: `data/raw/nature_us_china.jsonl` | 3 | US-China geopolitical framing |

## Hypotheses

See [hypotheses.md](hypotheses.md) for the full set of pre-registered research hypotheses.

## License

MIT

## Installing all LLMs
```bash
# Qwen (already in TODO) — ~18GB
uv run python -c "import mlx_lm; mlx_lm.load('mlx-community/Qwen3-32B-4bit')"

# Llama 3.3 70B — ~40GB (largest, needs ~48GB RAM)
uv run python -c "import mlx_lm; mlx_lm.load('mlx-community/Llama-3.3-70B-Instruct-4bit')"

# Mistral Small 24B — ~14GB
uv run python -c "import mlx_lm; mlx_lm.load('mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit')"

# Gemma 4 31B — ~18GB
uv run python -c "import mlx_lm; mlx_lm.load('mlx-community/gemma-4-31b-it-4bit')"

# DeepSeek-R1 Distill 32B — ~18GB
uv run python -c "import mlx_lm; mlx_lm.load('mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit')"
```