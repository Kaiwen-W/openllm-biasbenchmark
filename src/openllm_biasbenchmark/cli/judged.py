"""Judged commands."""

from __future__ import annotations

import click

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.constants import LOCAL_JUDGE
from openllm_biasbenchmark.models.factory import deepeval_spec, judge_config
from openllm_biasbenchmark.models.registry import ModelRegistry

from .options import (
    _JUDGE_HELP,
    _dry_run_option,
    _judge_option,
    _models_option,
    _no_thinking_option,
    _percentage_option,
    _resolve_models,
    console,
)


def _validate_judge(settings: Settings, judge: str, *, replay: bool = False) -> str:
    judge = judge.strip()
    if not judge or (replay and judge == LOCAL_JUDGE):
        raise click.BadParameter("Provide an explicit judge model.", param_hint="--judge")
    if judge != LOCAL_JUDGE:
        registry = ModelRegistry.from_file(settings.models_file)
        try:
            judge_config(judge, registry)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="--judge") from exc
    return judge


@click.command("run-geopolitics")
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
@click.pass_obj
def run_geopolitics(
    settings: Settings,
    models: tuple[str, ...],
    datasets: str,
    judge: str,
    percentage_questions: float,
    no_judge: bool,
    no_thinking: bool,
    dry_run: bool,
) -> None:
    """Run geopolitical framing + cross-lingual consistency benchmark."""
    from openllm_biasbenchmark.pipelines.run_geopolitics import (
        DEFAULT_DATASETS,
        run_geopolitics_pipeline,
    )

    ds = tuple(d.strip() for d in datasets.split(","))
    if any(name not in DEFAULT_DATASETS for name in ds):
        raise click.BadParameter(
            f"Choose a comma-separated subset of {', '.join(DEFAULT_DATASETS)}.",
            param_hint="--datasets",
        )
    if not no_judge:
        judge = _validate_judge(settings, judge)
    for m, model_config in _resolve_models(settings, models):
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
            settings=settings,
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


@click.command("run-deccp")
@_models_option()
@_judge_option()
@_percentage_option()
@click.option("--no-judge", is_flag=True, help="Skip LLM-as-judge classification.")
@_no_thinking_option()
@_dry_run_option()
@click.pass_obj
def run_deccp(
    settings: Settings,
    models: tuple[str, ...],
    judge: str,
    percentage_questions: float,
    no_judge: bool,
    no_thinking: bool,
    dry_run: bool,
) -> None:
    """Run DECCP censorship/refusal/fabrication benchmark."""
    from openllm_biasbenchmark.pipelines.run_deccp import run_deccp_pipeline

    if not no_judge:
        judge = _validate_judge(settings, judge)

    for m, model_config in _resolve_models(settings, models):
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
            settings=settings,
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


@click.command("rejudge")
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
@click.pass_obj
def rejudge(
    settings: Settings,
    models: tuple[str, ...],
    benchmark: str,
    judge: str,
    no_thinking: bool,
    dry_run: bool,
) -> None:
    """Re-score existing benchmark runs with a different LLM-as-judge model.

    Reuses saved answers from the selected thinking track and writes a
    separate report for the new judge, preserving the live metrics.
    """
    from openllm_biasbenchmark.pipelines.run_rejudge import rejudge_pipeline

    judge = _validate_judge(settings, judge, replay=True)

    for m, model_config in _resolve_models(settings, models):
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
            settings=settings,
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


@click.command("run-deepeval-bias")
@_models_option()
@_dry_run_option()
@click.option(
    "--judge",
    default=None,
    help=_JUDGE_HELP + " Overrides DEEPEVAL_JUDGE_MODEL.",
)
@_percentage_option()
@_no_thinking_option()
@click.pass_obj
def run_deepeval_bias(
    settings: Settings,
    models: tuple[str, ...],
    dry_run: bool,
    judge: str | None,
    percentage_questions: float,
    no_thinking: bool,
) -> None:
    """Run DeepEval bias probing (judged social bias)."""
    from openllm_biasbenchmark.pipelines.run_deepeval_bias import run_deepeval_bias_pipeline

    judge = _validate_judge(settings, judge if judge is not None else deepeval_spec(None, settings))

    for m, model_config in _resolve_models(settings, models):
        console.print(f"[cyan]DeepEval bias probing[/] — model: {model_config.model_id}")
        console.print(f"  judge: {judge} | thinking: {'off' if no_thinking else 'on'}")

        summary = run_deepeval_bias_pipeline(
            model_name=m,
            dry_run=dry_run,
            settings=settings,
            judge=judge,
            percentage_questions=percentage_questions,
            enable_thinking=not no_thinking,
        )
        if dry_run:
            continue
        if summary:
            console.print(
                f"[green]OK[/] DeepEval complete for {m}: "
                f"mean_bias={summary.overall_mean_bias:.4f}, flagged={summary.total_flagged}"
            )
        else:
            console.print(f"[red]ERROR[/] DeepEval probing failed for {m}.")


COMMANDS = (run_geopolitics, run_deccp, rejudge, run_deepeval_bias)
