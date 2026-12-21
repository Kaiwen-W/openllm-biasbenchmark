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

import logging
import sys

import click
from jsonschema import ValidationError

from openllm_biasbenchmark.config import (
    GenerationConfig,
    Settings,
    setup_logging,
)
from openllm_biasbenchmark.datasets.base import DatasetUnavailable

from . import inspection, judged, social, stubs
from .options import console

logger = logging.getLogger(__name__)


class BenchmarkGroup(click.Group):
    def invoke(self, ctx: click.Context):
        try:
            return super().invoke(ctx)
        except DatasetUnavailable as exc:
            raise click.ClickException(str(exc)) from exc


@click.group(cls=BenchmarkGroup)
@click.option(
    "--log-level",
    default=None,
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
    help="Override the LOG_LEVEL environment variable (default: INFO).",
)
@click.pass_context
def cli(ctx: click.Context, log_level: str | None) -> None:
    """OpenLLM-BiasBenchmark — LLM bias evaluation framework."""
    settings = ctx.obj or Settings.load()
    ctx.obj = settings
    setup_logging(log_level or settings.log_level)
    settings.ensure_dirs()

    # Validate generation config at startup
    try:
        gen_config = GenerationConfig.from_file(settings.generation_file)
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


for commands in (inspection.COMMANDS, judged.COMMANDS, social.COMMANDS, stubs.COMMANDS):
    for command in commands:
        cli.add_command(command)


def main() -> None:
    """Entry point."""
    cli()


if __name__ == "__main__":
    main()
