"""Shared Click options and model resolution."""

from __future__ import annotations

import click
from rich.console import Console

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.models.registry import ModelConfig, ModelRegistry

console = Console()


def _resolve_models(settings: Settings, names: tuple[str, ...]) -> list[tuple[str, ModelConfig]]:
    """Resolve model aliases up front, reporting unknown names as a clean CLI error.

    The registry already composes a helpful message listing the valid aliases;
    raising it as a ``click.UsageError`` puts that in front of the user instead
    of a ``KeyError`` traceback. Resolving the whole batch before any inference
    starts also means a typo in the third ``--models`` value fails immediately
    rather than after the first two models have already run.
    """
    registry = ModelRegistry.from_file(settings.models_file)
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
    "a registry model short name to load a separate registered judge, "
    "or an API model name (e.g. gpt-4o, meta-llama/Llama-3.3-70B-Instruct) "
    "served via JUDGE_API_KEY/JUDGE_BASE_URL."
)


def _judge_option(*, required: bool = False, help_extra: str = ""):
    """Shared ``--judge`` option for commands routing through ``resolve_judge_runner``.

    Defaults to the local self-judge unless ``required``, which commands like
    ``rejudge`` use because re-judging with the same model is meaningless.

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
