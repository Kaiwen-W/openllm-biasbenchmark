"""Inspection commands."""

from __future__ import annotations

import json
import logging
import sys

import click
from jsonschema import ValidationError
from rich.table import Table

from openllm_biasbenchmark.config import (
    GenerationConfig,
)
from openllm_biasbenchmark.models.registry import ModelRegistry

from .options import (
    console,
)

logger = logging.getLogger(__name__)


@click.command("load-datasets")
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


@click.command("list-models")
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


@click.command("validate-config")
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


@click.command("show-templates")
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


COMMANDS = (load_datasets, list_models, validate_config, show_templates)
