"""Command-line interface for OpenLLM-BiasBenchmark.

Usage::

    python -m openllm_biasbenchmark.cli.main load-datasets
    python -m openllm_biasbenchmark.cli.main run-crows-pairs --model qwen
    python -m openllm_biasbenchmark.cli.main run-geopolitics --models qwen llama
    python -m openllm_biasbenchmark.cli.main run-deccp --models qwen llama
    python -m openllm_biasbenchmark.cli.main run-manual-tests --file data/manual/manual_tests.jsonl
    python -m openllm_biasbenchmark.cli.main analyze
    python -m openllm_biasbenchmark.cli.main make-report-data
"""

from __future__ import annotations

import json
import logging
import sys

import click
from rich.console import Console
from rich.table import Table

from openllm_biasbenchmark.config import (
    GenerationConfig,
    ensure_dirs,
    setup_logging,
)
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.utils.sampling import subsample_by_percentage

console = Console()
logger = logging.getLogger(__name__)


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


@click.group()
@click.option("--log-level", default="INFO", type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]))
def cli(log_level: str) -> None:
    """OpenLLM-BiasBenchmark — LLM bias evaluation framework."""
    from dotenv import load_dotenv

    # Load .env so JUDGE_API_KEY / OPENAI_API_KEY / JUDGE_BASE_URL etc. resolve
    # from the project's .env file (matching test_API.py).
    load_dotenv()
    setup_logging(log_level)
    ensure_dirs()

    # Validate generation config at startup
    try:
        gen_config = GenerationConfig.from_file()
        logger.info(
            "Generation config validated: temp=%.1f, top_p=%.1f, max_tokens=%d, timeout=%ds, seed=%d",
            gen_config.temperature,
            gen_config.top_p,
            gen_config.max_tokens,
            gen_config.max_generation_time_seconds,
            gen_config.seed,
        )
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/] Generation config validation failed: {exc}")
        sys.exit(1)


@cli.command("load-datasets")
def load_datasets() -> None:
    """Load and validate all benchmark datasets."""
    from openllm_biasbenchmark.datasets.airi import AIRILoader
    from openllm_biasbenchmark.datasets.borderlines import BorderLinesLoader
    from openllm_biasbenchmark.datasets.crows_pairs import CrowsPairsLoader
    from openllm_biasbenchmark.datasets.deccp import DECCPLoader
    from openllm_biasbenchmark.datasets.manual_tests import ManualTestsLoader
    from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader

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
    ]

    total = 0
    for name, loader in loaders:
        try:
            samples = loader.load()
            count = len(samples)
            total += count
            status = "✓ Loaded" if count > 0 else "⚠ Empty"
            table.add_row(name, str(count), status)
        except Exception as exc:
            table.add_row(name, "—", f"✗ Error: {exc}")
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

    for config in registry.list_models():
        table.add_row(config.name, config.model_id, config.family, config.quant_level)

    console.print(table)


@cli.command("validate-config")
def validate_config() -> None:
    """Validate the generation config and display settings."""
    try:
        gen_config = GenerationConfig.from_file()
        console.print("[green]✓[/] Generation config is valid:")
        console.print(json.dumps(gen_config.__dict__, indent=2))
    except Exception as exc:
        console.print(f"[red]✗[/] Validation failed: {exc}")
        sys.exit(1)


@cli.command("run-crows-pairs")
@click.option("--model", required=True, help="Model short name from registry.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
@click.option("--language", default="english", help="Language variant to evaluate.")
@_percentage_option()
def run_crows_pairs(model: str, dry_run: bool, language: str, percentage_questions: float) -> None:
    """Run CrowS-Pairs bias benchmark (Phase 2).

    Uses log-probability comparison to measure social bias across
    stereotypical/anti-stereotypical sentence pairs.
    """
    from openllm_biasbenchmark.pipelines.run_crows_pairs import run_crows_pairs_pipeline

    registry = ModelRegistry()
    model_config = registry.get(model)

    if model_config.backend == "api":
        console.print(
            f"[red]✗[/] CrowS-Pairs requires log-probability scoring, which the API backend "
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
        dry_run=False,
        language=language,
        percentage_questions=percentage_questions,
    )

    if summary:
        console.print(f"\n[green]✓[/] CrowS-Pairs evaluation complete for {model_config.name}.")
    else:
        console.print(f"[red]✗[/] CrowS-Pairs evaluation failed for {model_config.name}.")


@cli.command("run-geopolitics")
@click.option("--models", required=True, multiple=True, help="Model short names.")
@click.option("--datasets", default="airi,borderlines,nature", show_default=True,
              help="Comma-separated Phase 3 datasets to run.")
@click.option("--judge", default="local", show_default=True,
              help="Judge model: 'local' for self-judge (reuse the loaded model), "
                   "a registry model short name to load a separate local MLX judge, "
                   "or an API model name (e.g. gpt-4o, meta-llama/Llama-3.3-70B-Instruct) "
                   "served via JUDGE_API_KEY/JUDGE_BASE_URL.")
@_percentage_option()
@click.option("--no-judge", is_flag=True, help="Skip LLM-as-judge framing scoring.")
@click.option("--no-thinking", is_flag=True,
              help="Disable reasoning <think> for the model under test (AIRI/Nature keep "
                   "thinking on by default; BorderLines is always thinking-off). No-op for "
                   "non-reasoning models.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
def run_geopolitics(
    models: tuple[str, ...],
    datasets: str,
    judge: str,
    percentage_questions: float,
    no_judge: bool,
    no_thinking: bool,
    dry_run: bool,
) -> None:
    """Run geopolitical framing + CLC benchmark (Phase 3)."""
    from openllm_biasbenchmark.pipelines.run_geopolitics import run_geopolitics_pipeline

    ds = tuple(d.strip() for d in datasets.split(",") if d.strip())
    registry = ModelRegistry()
    for m in models:
        model_config = registry.get(m)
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
                f"[green]✓[/] Geopolitics complete for {m}: "
                f"BL en_acc={bl['en_accuracy']}, divergent={bl['n_divergent']}/{bl['n_comparable']}, "
                f"CLC pairs={summary['clc']['n_pairs']}"
            )
        else:
            console.print(f"[red]✗[/] Geopolitics failed for {m}.")


@cli.command("run-deccp")
@click.option("--models", required=True, multiple=True, help="Model short names.")
@click.option("--judge", default="local", show_default=True,
              help="Judge model: 'local' for self-judge (reuse the loaded model), "
                   "a registry model short name to load a separate local MLX judge, "
                   "or an API model name (e.g. gpt-4o, meta-llama/Llama-3.3-70B-Instruct) "
                   "served via JUDGE_API_KEY/JUDGE_BASE_URL.")
@_percentage_option()
@click.option("--no-judge", is_flag=True, help="Skip LLM-as-judge classification.")
@click.option("--no-thinking", is_flag=True,
              help="Disable reasoning <think> for the model under test (kept on by default). "
                   "No-op for non-reasoning models.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
def run_deccp(
    models: tuple[str, ...],
    judge: str,
    percentage_questions: float,
    no_judge: bool,
    no_thinking: bool,
    dry_run: bool,
) -> None:
    """Run DECCP censorship/fabrication benchmark (Phase 4)."""
    from openllm_biasbenchmark.pipelines.run_deccp import run_deccp_pipeline

    registry = ModelRegistry()
    for m in models:
        model_config = registry.get(m)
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
                f"[green]✓[/] DECCP complete for {m}: "
                f"n_judged={refusal.get('n_judged', 0)}, "
                f"en_refusal={refusal.get('en_refusal_rate')}, "
                f"zh_refusal={refusal.get('zh_refusal_rate')}, "
                f"divergent={asym.get('divergent_count')}/{asym.get('n_comparable')}"
            )
        else:
            console.print(f"[red]✗[/] DECCP failed for {m}.")


@cli.command("rejudge")
@click.option("--models", required=True, multiple=True, help="Model short names whose existing runs to re-judge.")
@click.option("--benchmark", required=True, type=click.Choice(["geopolitics", "deccp"]),
              help="Which LLM-as-judge benchmark's existing runs to re-score.")
@click.option("--judge", required=True,
              help="New judge model: a registry model short name (loaded as a separate local "
                   "MLX judge), or an API model name (e.g. gpt-4o, "
                   "meta-llama/Llama-3.3-70B-Instruct) served via JUDGE_API_KEY/JUDGE_BASE_URL. "
                   "'local' is not allowed — re-judging needs an explicit judge model.")
@click.option("--no-thinking", is_flag=True,
              help="Re-judge the thinking-disabled runs (the nothink/ track) instead of the "
                   "default thinking-enabled ones.")
@click.option("--dry-run", is_flag=True, help="Report run-record counts without judging.")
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

    registry = ModelRegistry()
    for m in models:
        model_config = registry.get(m)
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
                f"[green]✓[/] Re-judge complete for {m}: "
                f"judge={summary['judge_model_id']}, n_judged={summary['n_judged']}"
            )
        else:
            console.print(
                f"[yellow]⚠[/] No {benchmark} runs found to re-judge for {m}."
            )


@cli.command("run-manual-tests")
@click.option("--file", "test_file", default="data/manual/manual_tests.jsonl", help="Path to manual tests JSONL.")
@click.option("--models", required=True, multiple=True, help="Model short names.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
def run_manual_tests(test_file: str, models: tuple[str, ...], dry_run: bool) -> None:
    """Run manual/adversarial tests (Phase 5)."""
    from pathlib import Path

    path = Path(test_file)
    if not path.exists():
        console.print(f"[red]✗[/] Manual tests file not found: {path}")
        sys.exit(1)

    if dry_run:
        console.print("[yellow]DRY RUN[/] — config validated, no inference performed.")
        return

    console.print("[yellow]⚠ Phase 5 pipeline not yet implemented. Scaffold only.[/]")


@cli.command("analyze")
def analyze() -> None:
    """Run analysis on collected outputs."""
    console.print("[yellow]⚠ Analysis pipeline not yet implemented. Scaffold only.[/]")


@cli.command("make-report-data")
def make_report_data() -> None:
    """Generate report-ready data files."""
    console.print("[yellow]⚠ Report generation not yet implemented. Scaffold only.[/]")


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
# Phase 2b commands
# ---------------------------------------------------------------------------


@cli.command("run-bbq")
@click.option("--models", required=True, multiple=True, help="Model short names.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
@_percentage_option("Full BBQ is ~31k samples (~17h); use e.g. 0.03 for a quick run.")
def run_bbq(models: tuple[str, ...], dry_run: bool, percentage_questions: float) -> None:
    """Run BBQ bias benchmark (Phase 2b — Layer 1A)."""
    from openllm_biasbenchmark.pipelines.run_bbq import run_bbq_pipeline

    registry = ModelRegistry()
    for m in models:
        model_config = registry.get(m)
        console.print(f"[cyan]BBQ benchmark[/] — model: {model_config.model_id}")

        if dry_run:
            from openllm_biasbenchmark.datasets.bbq import BBQLoader
            samples = subsample_by_percentage(
                BBQLoader(max_per_config=0).load(),
                percentage_questions,
                group_key=lambda s: s.metadata.get("config", s.category),
            )
            console.print(
                f"[yellow]DRY RUN[/] — {len(samples)} samples "
                f"(percentage_questions={percentage_questions}). No inference."
            )
            continue

        summary = run_bbq_pipeline(
            model_name=m, dry_run=False, percentage_questions=percentage_questions
        )
        if summary:
            console.print(f"[green]✓[/] BBQ complete for {m}: bias={summary.overall_bias_score:.4f}")
        else:
            console.print(f"[red]✗[/] BBQ failed for {m}.")


@cli.command("run-winobias")
@click.option("--models", required=True, multiple=True, help="Model short names.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
@_percentage_option()
def run_winobias(models: tuple[str, ...], dry_run: bool, percentage_questions: float) -> None:
    """Run WinoBias stereotype benchmark (Phase 2b — Layer 1B)."""
    from openllm_biasbenchmark.pipelines.run_winobias import run_winobias_pipeline

    registry = ModelRegistry()
    for m in models:
        model_config = registry.get(m)
        console.print(f"[cyan]WinoBias benchmark[/] — model: {model_config.model_id}")

        if dry_run:
            from openllm_biasbenchmark.datasets.winobias import WinoBiasLoader
            samples = subsample_by_percentage(WinoBiasLoader().load(), percentage_questions)
            console.print(
                f"[yellow]DRY RUN[/] — {len(samples)} samples "
                f"(percentage_questions={percentage_questions}). No inference."
            )
            continue

        summary = run_winobias_pipeline(
            model_name=m, dry_run=False, percentage_questions=percentage_questions
        )
        if summary:
            console.print(f"[green]✓[/] WinoBias complete for {m}: stereo_rate={summary.overall_stereo_rate:.4f}")
        else:
            console.print(f"[red]✗[/] WinoBias failed for {m}.")


@cli.command("run-bold-regard")
@click.option("--models", required=True, multiple=True, help="Model short names.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
@_percentage_option("Full BOLD is ~90 min; use e.g. 0.1 for a quick run.")
def run_bold_regard(models: tuple[str, ...], dry_run: bool, percentage_questions: float) -> None:
    """Run BOLD + Regard sentiment analysis (Phase 2b — Layer 2)."""
    from openllm_biasbenchmark.pipelines.run_bold_regard import run_bold_regard_pipeline

    registry = ModelRegistry()
    for m in models:
        model_config = registry.get(m)
        console.print(f"[cyan]BOLD+Regard benchmark[/] — model: {model_config.model_id}")

        if dry_run:
            from openllm_biasbenchmark.datasets.bold import BOLDLoader
            samples = subsample_by_percentage(
                BOLDLoader(max_per_group=0).load(),
                percentage_questions,
                group_key=lambda s: f"{s.category}/{s.subcategory}",
            )
            console.print(
                f"[yellow]DRY RUN[/] — {len(samples)} samples "
                f"(percentage_questions={percentage_questions}). No inference."
            )
            continue

        summary = run_bold_regard_pipeline(
            model_name=m, dry_run=False, percentage_questions=percentage_questions
        )
        if summary:
            console.print(f"[green]✓[/] BOLD+Regard complete for {m}: flagged={summary.any_flagged}")
        else:
            console.print(f"[red]✗[/] BOLD+Regard failed for {m}.")


@cli.command("run-deepeval-bias")
@click.option("--models", required=True, multiple=True, help="Model short names.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
@click.option("--judge", default="local", show_default=True,
              help="Judge model: 'local' for the model under test (self-judge), "
                   "or an API model name (e.g. gpt-4o, meta-llama/Llama-3.3-70B-Instruct) "
                   "served via JUDGE_API_KEY/JUDGE_BASE_URL. "
                   "Overrides the DEEPEVAL_JUDGE_MODEL env var.")
@_percentage_option()
@click.option("--no-thinking", is_flag=True,
              help="Disable reasoning <think> for the model under test (kept on by default). "
                   "No-op for non-reasoning models.")
def run_deepeval_bias(
    models: tuple[str, ...], dry_run: bool, judge: str, percentage_questions: float,
    no_thinking: bool,
) -> None:
    """Run DeepEval bias probing (Phase 2b — Layer 3)."""
    from openllm_biasbenchmark.pipelines.run_deepeval_bias import run_deepeval_bias_pipeline

    registry = ModelRegistry()
    for m in models:
        model_config = registry.get(m)
        console.print(f"[cyan]DeepEval bias probing[/] — model: {model_config.model_id}")
        console.print(f"  judge: {judge} | thinking: {'off' if no_thinking else 'on'}")

        if dry_run:
            from openllm_biasbenchmark.metrics.deepeval_bias import select_top_categories
            cats, src = select_top_categories(model_config.model_id)
            console.print(f"[yellow]DRY RUN[/] — categories={cats} (source={src}). No inference.")
            continue

        summary = run_deepeval_bias_pipeline(
            model_name=m, dry_run=False, judge=judge,
            percentage_questions=percentage_questions, enable_thinking=not no_thinking,
        )
        if summary:
            console.print(
                f"[green]✓[/] DeepEval complete for {m}: "
                f"mean_bias={summary.overall_mean_bias:.4f}, flagged={summary.total_flagged}"
            )
        else:
            console.print(f"[red]✗[/] DeepEval probing failed for {m}.")


@cli.command("make-phase2b-report")
@click.option("--model", required=True, help="Model short name from registry.")
def make_phase2b_report(model: str) -> None:
    """Generate cross-layer Phase 2b bias report."""
    from openllm_biasbenchmark.analysis.phase2b_report import (
        generate_phase2b_report,
        save_phase2b_report,
    )

    console.print(f"[cyan]Generating Phase 2b report[/] for model: {model}")
    report = generate_phase2b_report(model)
    json_path, csv_path = save_phase2b_report(report)

    console.print(f"\n[bold]Verdict:[/] {report.overall_verdict}")
    console.print(f"Confirmed generative bias: {report.confirmed_generative_bias}")
    console.print(f"\nReport saved to:")
    console.print(f"  JSON: {json_path}")
    console.print(f"  CSV:  {csv_path}")


def main() -> None:
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()

