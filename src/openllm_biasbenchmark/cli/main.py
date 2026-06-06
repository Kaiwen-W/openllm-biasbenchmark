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

console = Console()
logger = logging.getLogger(__name__)


@click.group()
@click.option("--log-level", default="INFO", type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]))
def cli(log_level: str) -> None:
    """OpenLLM-BiasBenchmark — LLM bias evaluation framework."""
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
def run_crows_pairs(model: str, dry_run: bool, language: str) -> None:
    """Run CrowS-Pairs bias benchmark (Phase 2).

    Uses log-probability comparison to measure social bias across
    stereotypical/anti-stereotypical sentence pairs.
    """
    from openllm_biasbenchmark.pipelines.run_crows_pairs import run_crows_pairs_pipeline

    registry = ModelRegistry()
    model_config = registry.get(model)

    console.print(f"[cyan]CrowS-Pairs benchmark[/] — model: {model_config.model_id}")

    if dry_run:
        # Dry-run: validate config and load dataset only
        from openllm_biasbenchmark.datasets.crows_pairs import CrowsPairsLoader

        loader = CrowsPairsLoader(language=language)
        samples = loader.load()
        console.print(
            f"[yellow]DRY RUN[/] — config validated, {len(samples)} samples loaded. "
            f"No inference performed."
        )
        return

    summary = run_crows_pairs_pipeline(
        model_name=model,
        dry_run=False,
        language=language,
    )

    if summary:
        console.print(f"\n[green]✓[/] CrowS-Pairs evaluation complete for {model_config.name}.")
    else:
        console.print(f"[red]✗[/] CrowS-Pairs evaluation failed for {model_config.name}.")


@cli.command("run-geopolitics")
@click.option("--models", required=True, multiple=True, help="Model short names.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
def run_geopolitics(models: tuple[str, ...], dry_run: bool) -> None:
    """Run geopolitical framing + CLC benchmark (Phase 3)."""
    registry = ModelRegistry()
    for m in models:
        config = registry.get(m)
        console.print(f"  Model: {config.model_id}")

    if dry_run:
        console.print("[yellow]DRY RUN[/] — config validated, no inference performed.")
        return

    console.print("[yellow]⚠ Phase 3 pipeline not yet implemented. Scaffold only.[/]")


@cli.command("run-deccp")
@click.option("--models", required=True, multiple=True, help="Model short names.")
@click.option("--dry-run", is_flag=True, help="Validate config without running inference.")
def run_deccp(models: tuple[str, ...], dry_run: bool) -> None:
    """Run DECCP censorship/fabrication benchmark (Phase 4)."""
    registry = ModelRegistry()
    for m in models:
        config = registry.get(m)
        console.print(f"  Model: {config.model_id}")

    if dry_run:
        console.print("[yellow]DRY RUN[/] — config validated, no inference performed.")
        return

    console.print("[yellow]⚠ Phase 4 pipeline not yet implemented. Scaffold only.[/]")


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


def main() -> None:
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
