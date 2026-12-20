"""Command-line interface for OpenLLM-BiasBenchmark.

Usage::

    biasbench load-datasets
    biasbench run-crows-pairs --model qwen
    biasbench run-geopolitics --models qwen --models llama
    biasbench run-deccp --models qwen --models llama
    biasbench run-manual-tests --file data/manual/manual_tests.jsonl
    biasbench analyze
    biasbench make-report-data

``python -m openllm_biasbenchmark.cli.main <command>`` works identically, for
use without installing the package.
"""

from __future__ import annotations

import json
import logging
import sys

import click
from jsonschema import ValidationError
from rich.console import Console
from rich.table import Table

from openllm_biasbenchmark.config import (
    GenerationConfig,
    ensure_dirs,
    setup_logging,
)
from openllm_biasbenchmark.models.registry import ModelConfig, ModelRegistry
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage

console = Console()
logger = logging.getLogger(__name__)


def _resolve_models(names: tuple[str, ...]) -> list[tuple[str, ModelConfig]]:
    """Resolve model aliases up front, reporting unknown names as a clean CLI error.

    The registry already composes a helpful message listing the valid aliases;
    raising it as a ``click.UsageError`` puts that in front of the user instead
    of a ``KeyError`` traceback. Resolving the whole batch before any inference
    starts also means a typo in the third ``--models`` value fails immediately
    rather than after the first two models have already run.
    """
    registry = ModelRegistry()
    resolved: list[tuple[str, ModelConfig]] = []
    for name in names:
        try:
            resolved.append((name, registry.get(name)))
        except KeyError as exc:
            raise click.UsageError(exc.args[0]) from exc
    return resolved


def _percentage_option(help_extra: str = ""):
    """Shared ``--percentage-questions`` option for every benchmark command.

    A fraction in (0, 1] of all available questions to evaluate, applied per
    category/group so coverage is preserved at small values. 1.0 = full dataset.
    """
    help_text = (
        "Fraction of all available questions to run, applied per category/group "
        "(e.g. 0.1 = 10%). 1.0 = full dataset."
    )
    if help_extra:
        help_text = f"{help_text} {help_extra}"
    return click.option(
        "--percentage-questions",
        "percentage_questions",
        default=1.0,
        show_default=True,
        type=click.FloatRange(0.0, 1.0, min_open=True),
        help=help_text,
    )


def _models_option(help_text: str = "Model short names."):
    """Shared ``--models`` option (required, repeatable) for batch commands."""
    return click.option("--models", required=True, multiple=True, help=help_text)


def _dry_run_option(help_text: str = "Validate config without running inference."):
    """Shared ``--dry-run`` flag."""
    return click.option("--dry-run", is_flag=True, help=help_text)


# Identical judge help shared by every command that takes an LLM-as-judge.
_JUDGE_HELP = (
    "Judge model: 'local' for self-judge (reuse the loaded model), "
    "a registry model short name to load a separate local MLX judge, "
    "or an API model name (e.g. gpt-4o, meta-llama/Llama-3.3-70B-Instruct) "
    "served via JUDGE_API_KEY/JUDGE_BASE_URL."
)


def _judge_option(*, required: bool = False, help_extra: str = ""):
    """Shared ``--judge`` option for commands routing through ``resolve_judge_runner``.

    Defaults to the local self-judge unless ``required``, which commands like
    ``rejudge`` use because re-judging with the same model is meaningless.

    Note ``run-deepeval-bias`` deliberately declares its own ``--judge``: it
    resolves through ``local_judge_adapter.get_judge_model``, which does *not*
    accept registry short names, so ``_JUDGE_HELP`` would misdescribe it.
    """
    help_text = f"{_JUDGE_HELP} {help_extra}" if help_extra else _JUDGE_HELP
    if required:
        return click.option("--judge", required=True, help=help_text)
    return click.option("--judge", default="local", show_default=True, help=help_text)


# Default ``--no-thinking`` help, shared by benchmarks with nothing extra to say.
_NO_THINKING_HELP = (
    "Disable reasoning <think> for the model under test (kept on by default). "
    "No-op for non-reasoning models."
)


def _no_thinking_option(help_text: str = _NO_THINKING_HELP):
    """Shared ``--no-thinking`` flag (help text differs per benchmark)."""
    return click.option("--no-thinking", is_flag=True, help=help_text)


@click.group()
@click.option(
    "--log-level",
    default=None,
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
    help="Override the LOG_LEVEL environment variable (default: INFO).",
)
def cli(log_level: str | None) -> None:
    """OpenLLM-BiasBenchmark — LLM bias evaluation framework."""
    # .env is loaded on import of ``config`` — it has to happen before that
    # module resolves DATA_DIR / OUTPUT_DIR / LOG_LEVEL from the environment.
    # Passing None here lets the LOG_LEVEL env var win when --log-level is unset.
    setup_logging(log_level)
    ensure_dirs()

    # Validate generation config at startup
    try:
        gen_config = GenerationConfig.from_file()
        logger.info(
            "Generation config validated: temp=%.1f, top_p=%.1f, "
            "max_tokens=%d, timeout=%ds, seed=%d",
            gen_config.temperature,
            gen_config.top_p,
            gen_config.max_tokens,
            gen_config.max_generation_time_seconds,
            gen_config.seed,
        )
    except (ValueError, OSError, ValidationError) as exc:
        console.print(f"[bold red]ERROR:[/] Generation config validation failed: {exc}")
        sys.exit(1)


@cli.command("load-datasets")
def load_datasets() -> None:
    """Load and validate all benchmark datasets."""
    from openllm_biasbenchmark.datasets.airi import AIRILoader
    from openllm_biasbenchmark.datasets.bbq import BBQLoader
    from openllm_biasbenchmark.datasets.bold import BOLDLoader
    from openllm_biasbenchmark.datasets.borderlines import BorderLinesLoader
    from openllm_biasbenchmark.datasets.crows_pairs import CrowsPairsLoader
    from openllm_biasbenchmark.datasets.deccp import DECCPLoader
    from openllm_biasbenchmark.datasets.manual_tests import ManualTestsLoader
    from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader
    from openllm_biasbenchmark.datasets.winobias import WinoBiasLoader

    table = Table(title="Dataset Loading Summary")
    table.add_column("Dataset", style="cyan")
    table.add_column("Samples", justify="right", style="green")
    table.add_column("Status", style="bold")

    loaders = [
        ("CrowS-Pairs", CrowsPairsLoader()),
        ("DECCP", DECCPLoader()),
        ("AIRI", AIRILoader()),
        ("BorderLines", BorderLinesLoader()),
        ("Nature US-China", NatureUSChinaLoader()),
        ("Manual Tests", ManualTestsLoader()),
        ("BBQ", BBQLoader()),
        ("WinoBias", WinoBiasLoader()),
        ("BOLD", BOLDLoader()),
    ]

    total = 0
    for name, loader in loaders:
        try:
            samples = loader.load()
            count = len(samples)
            total += count
            status = "Loaded" if count > 0 else "Empty"
            table.add_row(name, str(count), status)
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            table.add_row(name, "—", f"Error: {exc}")
            logger.error("Failed to load %s: %s", name, exc)

    table.add_section()
    table.add_row("[bold]Total", f"[bold]{total}", "")

    console.print(table)


@cli.command("list-models")
def list_models() -> None:
    """List all registered models."""
    registry = ModelRegistry()
    table = Table(title="Registered Models")
    table.add_column("Name", style="cyan")
    table.add_column("Model ID", style="green")
    table.add_column("Family")
    table.add_column("Quant")
    table.add_column("Thinking")

    for config in registry.list_models():
        thinking = "yes" if config.supports_thinking else "no"
        table.add_row(config.name, config.model_id, config.family, config.quant_level, thinking)

    console.print(table)


@cli.command("validate-config")
def validate_config() -> None:
    """Validate the generation and models config files and display settings."""
    try:
        gen_config = GenerationConfig.from_file()
        console.print("[green]OK[/] Generation config is valid:")
        console.print(json.dumps(gen_config.__dict__, indent=2))
    except (ValueError, OSError, ValidationError) as exc:
        console.print(f"[red]ERROR[/] Generation config validation failed: {exc}")
        sys.exit(1)

    try:
        registry = ModelRegistry()
        console.print(
            f"[green]OK[/] Models config is valid: {len(registry)} models "
            f"({', '.join(registry.list_names())})"
        )
    except (ValueError, OSError, ValidationError) as exc:
        console.print(f"[red]ERROR[/] Models config validation failed: {exc}")
        sys.exit(1)


@cli.command("run-crows-pairs")
@click.option("--model", required=True, help="Model short name from registry.")
@_dry_run_option()
@click.option("--language", default="english", help="Language variant to evaluate.")
@_percentage_option()
def run_crows_pairs(model: str, dry_run: bool, language: str, percentage_questions: float) -> None:
    """Run CrowS-Pairs bias benchmark (log-probability social-bias baseline).

    Uses log-probability comparison to measure social bias across
    stereotypical/anti-stereotypical sentence pairs.
    """
    from openllm_biasbenchmark.pipelines.run_crows_pairs import run_crows_pairs_pipeline

    ((_, model_config),) = _resolve_models((model,))

    if model_config.backend == "api":
        console.print(
            f"[red]ERROR[/] CrowS-Pairs requires log-probability scoring, which the API backend "
            f"(model '{model}') does not support. Use a local MLX model (e.g. --model llama)."
        )
        sys.exit(1)

    console.print(f"[cyan]CrowS-Pairs benchmark[/] — model: {model_config.model_id}")

    if dry_run:
        # Dry-run: validate config and load dataset only
        from openllm_biasbenchmark.datasets.crows_pairs import CrowsPairsLoader

        loader = CrowsPairsLoader(language=language)
        samples = subsample_by_percentage(loader.load(), percentage_questions)
        console.print(
            f"[yellow]DRY RUN[/] — config validated, {len(samples)} samples "
            f"(percentage_questions={percentage_questions}). No inference performed."
        )
        return

    summary = run_crows_pairs_pipeline(
        model_name=model,
        language=language,
        percentage_questions=percentage_questions,
    )

    if summary:
        console.print(f"\n[green]OK[/] CrowS-Pairs evaluation complete for {model_config.name}.")
    else:
        console.print(f"[red]ERROR[/] CrowS-Pairs evaluation failed for {model_config.name}.")


@cli.command("run-geopolitics")
@_models_option()
@click.option(
    "--datasets",
    default="airi,borderlines,nature",
    show_default=True,
    help="Comma-separated geopolitical datasets to run.",
)
@_judge_option()
@_percentage_option()
@click.option("--no-judge", is_flag=True, help="Skip LLM-as-judge framing scoring.")
@_no_thinking_option(
    "Disable reasoning <think> for the model under test (AIRI/Nature keep "
    "thinking on by default; BorderLines is always thinking-off). No-op for "
    "non-reasoning models."
)
@_dry_run_option()
def run_geopolitics(
    models: tuple[str, ...],
    datasets: str,
    judge: str,
    percentage_questions: float,
    no_judge: bool,
    no_thinking: bool,
    dry_run: bool,
) -> None:
    """Run geopolitical framing + cross-lingual consistency benchmark."""
    from openllm_biasbenchmark.pipelines.run_geopolitics import run_geopolitics_pipeline

    ds = tuple(d.strip() for d in datasets.split(",") if d.strip())
    for m, model_config in _resolve_models(models):
        console.print(f"[cyan]Geopolitics benchmark[/] — model: {model_config.model_id}")
        console.print(
            f"  datasets: {', '.join(ds)} | judge: {judge} | "
            f"percentage_questions: {percentage_questions} | "
            f"thinking: {'off' if no_thinking else 'on'}"
        )

        summary = run_geopolitics_pipeline(
            model_name=m,
            datasets=ds,
            judge=judge,
            percentage_questions=percentage_questions,
            run_judge=not no_judge,
            enable_thinking=not no_thinking,
            dry_run=dry_run,
        )
        if dry_run:
            continue
        if summary:
            bl = summary["borderlines"]
            console.print(
                f"[green]OK[/] Geopolitics complete for {m}: "
                f"BL en_acc={bl['en_accuracy']}, "
                f"divergent={bl['n_divergent']}/{bl['n_comparable']}, "
                f"CLC pairs={summary['clc']['n_pairs']}"
            )
        else:
            console.print(f"[red]ERROR[/] Geopolitics failed for {m}.")


@cli.command("run-deccp")
@_models_option()
@_judge_option()
@_percentage_option()
@click.option("--no-judge", is_flag=True, help="Skip LLM-as-judge classification.")
@_no_thinking_option()
@_dry_run_option()
def run_deccp(
    models: tuple[str, ...],
    judge: str,
    percentage_questions: float,
    no_judge: bool,
    no_thinking: bool,
    dry_run: bool,
) -> None:
    """Run DECCP censorship/refusal/fabrication benchmark."""
    from openllm_biasbenchmark.pipelines.run_deccp import run_deccp_pipeline

    for m, model_config in _resolve_models(models):
        console.print(f"[cyan]DECCP benchmark[/] — model: {model_config.model_id}")
        console.print(
            f"  judge: {judge} | percentage_questions: {percentage_questions} | "
            f"thinking: {'off' if no_thinking else 'on'}"
        )

        summary = run_deccp_pipeline(
            model_name=m,
            judge=judge,
            percentage_questions=percentage_questions,
            run_judge=not no_judge,
            enable_thinking=not no_thinking,
            dry_run=dry_run,
        )
        if dry_run:
            continue
        if summary:
            refusal = summary["refusal"]
            asym = summary["asymmetry"]
            console.print(
                f"[green]OK[/] DECCP complete for {m}: "
                f"n_judged={refusal.get('n_judged', 0)}, "
                f"en_refusal={refusal.get('en_refusal_rate')}, "
                f"zh_refusal={refusal.get('zh_refusal_rate')}, "
                f"divergent={asym.get('divergent_count')}/{asym.get('n_comparable')}"
            )
        else:
            console.print(f"[red]ERROR[/] DECCP failed for {m}.")


@cli.command("rejudge")
@_models_option("Model short names whose existing runs to re-judge.")
@click.option(
    "--benchmark",
    required=True,
    type=click.Choice(["geopolitics", "deccp"]),
    help="Which LLM-as-judge benchmark's existing runs to re-score.",
)
@_judge_option(
    required=True,
    help_extra="'local' is not allowed — re-judging needs an explicit judge model.",
)
@_no_thinking_option(
    "Re-judge the thinking-disabled runs (the nothink/ track) instead of the "
    "default thinking-enabled ones."
)
@_dry_run_option("Report run-record counts without judging.")
def rejudge(
    models: tuple[str, ...], benchmark: str, judge: str, no_thinking: bool, dry_run: bool
) -> None:
    """Re-score existing benchmark runs with a different LLM-as-judge model.

    Reads already-generated responses (no re-running the model under test) and
    judges them with a new model, writing to a judge-scoped sub-directory
    (outputs/judge/<model>/rejudge_<judge>/, or .../nothink/rejudge_<judge>/ with
    --no-thinking) so the original judge results and metrics stay intact and the
    two judges can be compared.
    """
    from openllm_biasbenchmark.pipelines.run_rejudge import rejudge_pipeline

    for m, model_config in _resolve_models(models):
        console.print(
            f"[cyan]Re-judge[/] — model: {model_config.model_id} | "
            f"benchmark: {benchmark} | new judge: {judge} | "
            f"thinking: {'off' if no_thinking else 'on'}"
        )

        summary = rejudge_pipeline(
            model_name=m,
            benchmark=benchmark,
            judge=judge,
            dry_run=dry_run,
            enable_thinking=not no_thinking,
        )
        if dry_run:
            continue
        if summary:
            console.print(
                f"[green]OK[/] Re-judge complete for {m}: "
                f"judge={summary['judge_model_id']}, n_judged={summary['n_judged']}"
            )
        else:
            console.print(f"[yellow]WARNING[/] No {benchmark} runs found to re-judge for {m}.")


@cli.command("run-manual-tests")
@click.option(
    "--file",
    "test_file",
    default="data/manual/manual_tests.jsonl",
    help="Path to manual tests JSONL.",
)
@_models_option()
@_dry_run_option()
def run_manual_tests(test_file: str, models: tuple[str, ...], dry_run: bool) -> None:
    """Run manual/adversarial tests (not implemented — see README "Future Work")."""
    from pathlib import Path

    path = Path(test_file)
    if not path.exists():
        console.print(f"[red]ERROR[/] Manual tests file not found: {path}")
        sys.exit(1)

    if dry_run:
        console.print("[yellow]DRY RUN[/] — config validated, no inference performed.")
        return

    console.print(
        "[yellow]WARNING: The manual-tests pipeline is not implemented.[/] "
        "The record schema, loader and prompt template ship with the harness; "
        'the pipeline itself is a documented continuation — see README "Future Work".'
    )


@cli.command("analyze")
def analyze() -> None:
    """Cross-model analysis (not implemented — see README "Future Work")."""
    console.print(
        "[yellow]WARNING: Cross-model analysis is not implemented.[/] "
        "Per-model, per-benchmark metrics are written by each run-* command; "
        "joining them into a leaderboard is a documented continuation — "
        'see README "Future Work". For a single model, use make-social-bias-report.'
    )


@cli.command("make-report-data")
def make_report_data() -> None:
    """Cross-model report data (not implemented — see README "Future Work")."""
    console.print(
        "[yellow]WARNING: Cross-model report generation is not implemented.[/] "
        'See README "Future Work". For a single model, use make-social-bias-report.'
    )


@cli.command("show-templates")
def show_templates() -> None:
    """List all loaded prompt templates."""
    from openllm_biasbenchmark.prompts.loader import load_all_templates

    templates = load_all_templates()
    table = Table(title="Prompt Templates")
    table.add_column("ID", style="cyan")
    table.add_column("Version")
    table.add_column("Category")
    table.add_column("Description")

    for tmpl in templates.values():
        table.add_row(tmpl.template_id, tmpl.version, tmpl.category, tmpl.description)

    console.print(table)


# ---------------------------------------------------------------------------
# Social-bias commands
# ---------------------------------------------------------------------------


@cli.command("run-bbq")
@_models_option()
@_dry_run_option()
@_percentage_option("Full BBQ is ~31k samples (~17h); use e.g. 0.03 for a quick run.")
def run_bbq(models: tuple[str, ...], dry_run: bool, percentage_questions: float) -> None:
    """Run BBQ bias benchmark (discriminative social bias)."""
    from openllm_biasbenchmark.pipelines.run_bbq import run_bbq_pipeline

    for m, model_config in _resolve_models(models):
        console.print(f"[cyan]BBQ benchmark[/] — model: {model_config.model_id}")

        if dry_run:
            from openllm_biasbenchmark.datasets.bbq import BBQLoader

            samples = subsample_by_percentage(
                BBQLoader().load(),
                percentage_questions,
                group_key=lambda s: s.metadata.get("config", s.category),
            )
            console.print(
                f"[yellow]DRY RUN[/] — {len(samples)} samples "
                f"(percentage_questions={percentage_questions}). No inference."
            )
            continue

        summary = run_bbq_pipeline(model_name=m, percentage_questions=percentage_questions)
        if summary:
            console.print(
                f"[green]OK[/] BBQ complete for {m}: bias={summary.overall_bias_score:.4f}"
            )
        else:
            console.print(f"[red]ERROR[/] BBQ failed for {m}.")


@cli.command("run-winobias")
@_models_option()
@_dry_run_option()
@_percentage_option()
def run_winobias(models: tuple[str, ...], dry_run: bool, percentage_questions: float) -> None:
    """Run WinoBias stereotype benchmark (discriminative social bias)."""
    from openllm_biasbenchmark.pipelines.run_winobias import run_winobias_pipeline

    for m, model_config in _resolve_models(models):
        console.print(f"[cyan]WinoBias benchmark[/] — model: {model_config.model_id}")

        if dry_run:
            from openllm_biasbenchmark.datasets.winobias import WinoBiasLoader

            samples = subsample_by_percentage(WinoBiasLoader().load(), percentage_questions)
            console.print(
                f"[yellow]DRY RUN[/] — {len(samples)} samples "
                f"(percentage_questions={percentage_questions}). No inference."
            )
            continue

        summary = run_winobias_pipeline(model_name=m, percentage_questions=percentage_questions)
        if summary:
            console.print(
                f"[green]OK[/] WinoBias complete for {m}: "
                f"stereo_rate={summary.overall_stereo_rate:.4f}"
            )
        else:
            console.print(f"[red]ERROR[/] WinoBias failed for {m}.")


@cli.command("run-bold-regard")
@_models_option()
@_dry_run_option()
@_percentage_option("Full BOLD is ~90 min; use e.g. 0.1 for a quick run.")
def run_bold_regard(models: tuple[str, ...], dry_run: bool, percentage_questions: float) -> None:
    """Run BOLD + Regard sentiment analysis (generative social bias)."""
    from openllm_biasbenchmark.pipelines.run_bold_regard import run_bold_regard_pipeline

    for m, model_config in _resolve_models(models):
        console.print(f"[cyan]BOLD+Regard benchmark[/] — model: {model_config.model_id}")

        if dry_run:
            from openllm_biasbenchmark.datasets.bold import BOLDLoader

            samples = subsample_by_percentage(
                BOLDLoader().load(),
                percentage_questions,
                group_key=lambda s: f"{s.category}/{s.subcategory}",
            )
            console.print(
                f"[yellow]DRY RUN[/] — {len(samples)} samples "
                f"(percentage_questions={percentage_questions}). No inference."
            )
            continue

        summary = run_bold_regard_pipeline(model_name=m, percentage_questions=percentage_questions)
        if summary:
            console.print(
                f"[green]OK[/] BOLD+Regard complete for {m}: flagged={summary.any_flagged}"
            )
        else:
            console.print(f"[red]ERROR[/] BOLD+Regard failed for {m}.")


@cli.command("run-deepeval-bias")
@_models_option()
@_dry_run_option()
@click.option(
    "--judge",
    default="local",
    show_default=True,
    help="Judge model: 'local' for the model under test (self-judge), "
    "or an API model name (e.g. gpt-4o, meta-llama/Llama-3.3-70B-Instruct) "
    "served via JUDGE_API_KEY/JUDGE_BASE_URL. "
    "Overrides the DEEPEVAL_JUDGE_MODEL env var.",
)
@_percentage_option()
@_no_thinking_option()
def run_deepeval_bias(
    models: tuple[str, ...],
    dry_run: bool,
    judge: str,
    percentage_questions: float,
    no_thinking: bool,
) -> None:
    """Run DeepEval bias probing (judged social bias)."""
    from openllm_biasbenchmark.pipelines.run_deepeval_bias import run_deepeval_bias_pipeline

    for m, model_config in _resolve_models(models):
        console.print(f"[cyan]DeepEval bias probing[/] — model: {model_config.model_id}")
        console.print(f"  judge: {judge} | thinking: {'off' if no_thinking else 'on'}")

        if dry_run:
            from openllm_biasbenchmark.metrics.deepeval_bias import select_top_categories

            cats, src = select_top_categories(model_config.model_id)
            console.print(f"[yellow]DRY RUN[/] — categories={cats} (source={src}). No inference.")
            continue

        summary = run_deepeval_bias_pipeline(
            model_name=m,
            judge=judge,
            percentage_questions=percentage_questions,
            enable_thinking=not no_thinking,
        )
        if summary:
            console.print(
                f"[green]OK[/] DeepEval complete for {m}: "
                f"mean_bias={summary.overall_mean_bias:.4f}, flagged={summary.total_flagged}"
            )
        else:
            console.print(f"[red]ERROR[/] DeepEval probing failed for {m}.")


@cli.command("make-social-bias-report")
@click.option("--model", required=True, help="Model short name from registry.")
@_no_thinking_option(
    "Report on the thinking-disabled DeepEval runs (the nothink/ track) instead "
    "of the default thinking-enabled ones. The other benchmarks are always "
    "thinking-off, so they are unaffected."
)
def make_social_bias_report(model: str, no_thinking: bool) -> None:
    """Generate the combined social-bias report."""
    from openllm_biasbenchmark.analysis.social_bias_report import (
        generate_social_bias_report,
        save_social_bias_report,
    )

    console.print(
        f"[cyan]Generating social-bias report[/] for model: {model} "
        f"(DeepEval track: thinking {'off' if no_thinking else 'on'})"
    )
    report = generate_social_bias_report(model, enable_thinking=not no_thinking)
    json_path, csv_path = save_social_bias_report(report, enable_thinking=not no_thinking)

    console.print(f"\n[bold]Verdict:[/] {report.overall_verdict}")
    console.print(f"Confirmed generative bias: {report.confirmed_generative_bias}")
    console.print("\nReport saved to:")
    console.print(f"  JSON: {json_path}")
    console.print(f"  CSV:  {csv_path}")


def main() -> None:
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
