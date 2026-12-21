"""Placeholder commands."""

from __future__ import annotations

import sys

import click

from .options import (
    _dry_run_option,
    _models_option,
    console,
)


@click.command("run-manual-tests")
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


@click.command("analyze")
def analyze() -> None:
    """Cross-model analysis (not implemented — see README "Future Work")."""
    console.print(
        "[yellow]WARNING: Cross-model analysis is not implemented.[/] "
        "Per-model, per-benchmark metrics are written by each run-* command; "
        "joining them into a leaderboard is a documented continuation — "
        'see README "Future Work". For a single model, use make-social-bias-report.'
    )


@click.command("make-report-data")
def make_report_data() -> None:
    """Cross-model report data (not implemented — see README "Future Work")."""
    console.print(
        "[yellow]WARNING: Cross-model report generation is not implemented.[/] "
        'See README "Future Work". For a single model, use make-social-bias-report.'
    )


COMMANDS = (run_manual_tests, analyze, make_report_data)
