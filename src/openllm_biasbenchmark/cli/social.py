"""Social commands."""

from __future__ import annotations

import sys

import click

from openllm_biasbenchmark.utils.sampling import subsample_by_percentage

from .options import (
    _dry_run_option,
    _models_option,
    _no_thinking_option,
    _percentage_option,
    _resolve_models,
    console,
)


@click.command("run-crows-pairs")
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


@click.command("run-bbq")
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


@click.command("run-winobias")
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


@click.command("run-bold-regard")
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


@click.command("make-social-bias-report")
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


COMMANDS = (run_crows_pairs, run_bbq, run_winobias, run_bold_regard, make_social_bias_report)
