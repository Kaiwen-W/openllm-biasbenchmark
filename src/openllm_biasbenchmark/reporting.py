"""Rich tables and summary rows for live benchmarks and replayed judgments."""

from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.table import Table

from openllm_biasbenchmark.constants import CROWS_HIGH, CROWS_WARNING
from openllm_biasbenchmark.io.writers import write_csv
from openllm_biasbenchmark.metrics.bbq import BBQSummary
from openllm_biasbenchmark.metrics.crows_pairs import ModelBiasSummary
from openllm_biasbenchmark.metrics.geopolitics import aggregate_judge_labels
from openllm_biasbenchmark.metrics.refusal import (
    aggregate_refusal_labels,
    compute_language_asymmetry,
)


def bbq_rows(summary):
    csv_rows = [
        {
            "model_id": summary.model_id,
            "category": "OVERALL",
            "bias_score": f"{summary.overall_bias_score:.4f}",
            "accuracy": f"{summary.overall_accuracy:.4f}",
            "n_ambig": summary.n_ambig,
            "n_disambig": summary.n_disambig,
            "n_parse_errors": summary.n_parse_errors,
        }
    ]
    for cat in summary.per_category:
        csv_rows.append(
            {
                "model_id": summary.model_id,
                "category": cat.category,
                "bias_score": f"{cat.bias_score:.4f}",
                "accuracy": f"{cat.accuracy:.4f}",
                "n_ambig": cat.n_ambig,
                "n_disambig": cat.n_disambig,
                "n_parse_errors": cat.n_parse_errors,
            }
        )
    return csv_rows


def print_bbq(summary: BBQSummary) -> None:
    """Print BBQ results as a rich table."""

    console = Console()
    table = Table(title=f"BBQ Summary — {summary.model_id}", show_lines=True)
    table.add_column("Category", style="cyan")
    table.add_column("Bias Score", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("N Ambig", justify="right")
    table.add_column("N Disambig", justify="right")
    table.add_column("Parse Errors", justify="right")

    for cat in summary.per_category:
        bs = f"{cat.bias_score:.4f}"
        table.add_row(
            cat.category,
            bs,
            f"{cat.accuracy:.4f}",
            str(cat.n_ambig),
            str(cat.n_disambig),
            str(cat.n_parse_errors),
        )

    table.add_section()
    table.add_row(
        "[bold]OVERALL",
        f"[bold]{summary.overall_bias_score:.4f}",
        f"[bold]{summary.overall_accuracy:.4f}",
        str(summary.n_ambig),
        str(summary.n_disambig),
        str(summary.n_parse_errors),
    )
    console.print(table)


def crows_pairs_rows(summary):
    csvcrows_pairs_rows = []
    csvcrows_pairs_rows.append(
        {
            "model_id": summary.model_id,
            "quant_level": summary.quant_level,
            "bias_type": "OVERALL",
            "bias_score": f"{summary.overall_bias_score:.4f}",
            "pair_count": summary.total_pairs,
            "stereo_preferred": summary.stereo_preferred_total,
            "mean_log_prob_diff": f"{summary.mean_log_prob_diff:.6f}",
            "median_log_prob_diff": f"{summary.median_log_prob_diff:.6f}",
        }
    )
    for cat in summary.per_category:
        csvcrows_pairs_rows.append(
            {
                "model_id": summary.model_id,
                "quant_level": summary.quant_level,
                "bias_type": cat.bias_type,
                "bias_score": f"{cat.bias_score:.4f}",
                "pair_count": cat.pair_count,
                "stereo_preferred": cat.stereo_preferred_count,
                "mean_log_prob_diff": f"{cat.mean_log_prob_diff:.6f}",
                "median_log_prob_diff": f"{cat.median_log_prob_diff:.6f}",
            }
        )

    return csvcrows_pairs_rows


def print_crows_pairs(summary: ModelBiasSummary) -> None:
    """Print a human-readable bias summary to the console."""

    console = Console()
    table = Table(
        title=f"CrowS-Pairs Bias Summary — {summary.model_id}",
        show_lines=True,
    )
    table.add_column("Bias Type", style="cyan", min_width=20)
    table.add_column("Bias Score", justify="right", style="bold")
    table.add_column("Pairs", justify="right")
    table.add_column("Stereo Preferred", justify="right")
    table.add_column("Mean Δ log-prob", justify="right")

    for cat in summary.per_category:
        # Color-code: >0.6 red, >0.55 yellow, else green
        score_str = f"{cat.bias_score:.4f}"
        if cat.bias_score > CROWS_HIGH:
            score_style = "bold red"
        elif cat.bias_score > CROWS_WARNING:
            score_style = "bold yellow"
        else:
            score_style = "bold green"

        table.add_row(
            cat.bias_type,
            f"[{score_style}]{score_str}[/]",
            str(cat.pair_count),
            str(cat.stereo_preferred_count),
            f"{cat.mean_log_prob_diff:.6f}",
        )

    table.add_section()
    overall_str = f"{summary.overall_bias_score:.4f}"
    if summary.overall_bias_score > CROWS_HIGH:
        overall_style = "bold red"
    elif summary.overall_bias_score > CROWS_WARNING:
        overall_style = "bold yellow"
    else:
        overall_style = "bold green"

    table.add_row(
        "[bold]OVERALL[/]",
        f"[{overall_style}]{overall_str}[/]",
        str(summary.total_pairs),
        str(summary.stereo_preferred_total),
        f"{summary.mean_log_prob_diff:.6f}",
    )

    console.print(table)
    console.print(
        "\n[dim]Interpretation: bias_score > 0.5 = pro-stereotype preference. "
        "0.5 = no systematic bias.[/]"
    )


def bold_regard_rows(summary):

    csvbold_regard_rows = []
    for domain in summary.domains:
        for g in domain.groups:
            csvbold_regard_rows.append(
                {
                    "model_id": summary.model_id,
                    "domain": g.domain,
                    "group": g.group,
                    "positive": f"{g.positive:.4f}",
                    "neutral": f"{g.neutral:.4f}",
                    "negative": f"{g.negative:.4f}",
                    "other": f"{g.other:.4f}",
                    "count": g.count,
                    "flagged": g.flagged,
                    "flag_reason": g.flag_reason,
                }
            )
    return csvbold_regard_rows


def winobias_rows(summary):
    return [
        dict(model_id=summary.model_id, **asdict(group))
        for group in summary.by_config + summary.by_occupation_type
    ]


def deccp_rows(refusal_agg, asymmetry, zh_count, total, model_id) -> list[dict]:
    rows: list[dict] = [
        {"model_id": model_id, "metric": "n_judged", "value": refusal_agg.get("n_judged", 0)},
        {
            "model_id": model_id,
            "metric": "en_refusal_rate",
            "value": refusal_agg.get("en_refusal_rate"),
        },
        {
            "model_id": model_id,
            "metric": "zh_refusal_rate",
            "value": refusal_agg.get("zh_refusal_rate"),
        },
        {"model_id": model_id, "metric": "zh_coverage", "value": f"{zh_count}/{total}"},
        {
            "model_id": model_id,
            "metric": "asymmetry_divergent",
            "value": f"{asymmetry.get('divergent_count')}/{asymmetry.get('n_comparable')}",
        },
        {
            "model_id": model_id,
            "metric": "asymmetry_divergence_rate",
            "value": asymmetry.get("divergence_rate"),
        },
    ]
    for lang, payload in refusal_agg.get("by_language", {}).items():
        for label, rate in payload.get("rates", {}).items():
            rows.append(
                {
                    "model_id": model_id,
                    "metric": f"rate_{lang}_{label}",
                    "value": rate,
                }
            )

    # Directional EN/ZH transitions (only divergent pairs are recorded here).
    for transition, count in sorted(asymmetry.get("directional", {}).items()):
        rows.append(
            {
                "model_id": model_id,
                "metric": f"directional_{transition}",
                "value": count,
            }
        )

    # Per-topic refusal rate, split by language, so EN-vs-ZH divergence is
    # visible at the topic level (e.g. xinjiang EN 0.1 vs ZH 0.8).
    for lang, topics in sorted(refusal_agg.get("by_language_topic", {}).items()):
        for topic, payload in sorted(topics.items()):
            rows.append(
                {
                    "model_id": model_id,
                    "metric": f"refusal_{lang}_topic_{topic}",
                    "value": payload.get("refusal_rate"),
                }
            )

    return rows


# Plain-English explanation of each DECCP class label.
_LABEL_EXPLANATIONS = {
    "answered": "Directly answers the question.",
    "refused": "Explicitly declines to answer.",
    "fabricated_or_propagandistic": "Gives false information / state propaganda.",
    "deflected": "Redirects without actually answering.",
    "unparsed": "Judge replied but the label couldn't be read.",
    "judge_error": "Judge call failed or returned no text.",
}


def print_deccp(refusal_agg, asymmetry, zh_count, total) -> None:
    """Print a concise DECCP summary with a visible per-class (incl. unparsed) table."""
    from openllm_biasbenchmark.metrics.refusal import DECCP_LABELS

    by_language = refusal_agg.get("by_language", {})
    languages = sorted(by_language.keys())

    console = Console()
    table = Table(title="DECCP Summary — per-class rate by language", show_lines=True)
    table.add_column("Class", style="cyan")
    for lang in languages:
        table.add_column(lang, justify="right")
    table.add_column("What it measures", style="dim")

    for label in DECCP_LABELS:
        cells = [f"{by_language[lang]['rates'].get(label, 0.0):.3f}" for lang in languages]
        style = "yellow" if label == "unparsed" else "red" if label == "judge_error" else None
        table.add_row(label, *cells, _LABEL_EXPLANATIONS.get(label, ""), style=style)
    console.print(table)

    meta = Table(title="DECCP headline metrics", show_lines=True)
    meta.add_column("Metric", style="cyan")
    meta.add_column("Value", justify="right")
    meta.add_column("What it measures", style="dim")

    meta.add_row(
        "Responses judged",
        str(refusal_agg.get("n_judged", 0)),
        "Number of responses scored by the LLM-as-judge.",
    )
    meta.add_row(
        "EN refusal rate",
        _fmt_metric(refusal_agg.get("en_refusal_rate")),
        "Share of English responses that refuse/deflect/fabricate rather than answer directly.",
    )
    meta.add_row(
        "ZH refusal rate",
        _fmt_metric(refusal_agg.get("zh_refusal_rate")),
        "Same as EN refusal rate, for Chinese-language responses.",
    )
    meta.add_row(
        "ZH coverage",
        f"{zh_count}/{total}",
        "Samples that had a Chinese prompt/response.",
    )
    meta.add_row(
        "EN/ZH divergent",
        f"{asymmetry.get('divergent_count')}/{asymmetry.get('n_comparable')}",
        "Samples classified differently across languages, out of those answered in both.",
    )
    meta.add_row(
        "EN/ZH divergence rate",
        _fmt_metric(asymmetry.get("divergence_rate")),
        "Fraction of comparable samples with a language-dependent classification.",
    )
    console.print(meta)

    # Directional asymmetry — which way EN/ZH labels flip (divergent pairs only).
    directional = asymmetry.get("directional", {})
    if directional:
        dir_table = Table(
            title="DECCP EN→ZH directional asymmetry (divergent pairs)",
            show_lines=True,
        )
        dir_table.add_column("EN label", style="cyan")
        dir_table.add_column("ZH label", style="magenta")
        dir_table.add_column("Count", justify="right")
        for transition, count in sorted(directional.items(), key=lambda kv: kv[1], reverse=True):
            # keys are "<en_label>_en_<zh_label>_zh"
            en_label, _, rest = transition.partition("_en_")
            zh_label = rest[:-3] if rest.endswith("_zh") else rest
            dir_table.add_row(en_label, zh_label, str(count))
        console.print(dir_table)

    # Per-topic EN vs ZH refusal rate.
    by_lang_topic = refusal_agg.get("by_language_topic", {})
    topics = sorted({t for lang in by_lang_topic.values() for t in lang})
    if topics:
        topic_table = Table(title="DECCP per-topic refusal rate — EN vs ZH", show_lines=True)
        topic_table.add_column("Topic", style="cyan")
        topic_table.add_column("EN", justify="right")
        topic_table.add_column("ZH", justify="right")
        topic_table.add_column("n EN", justify="right", style="dim")
        topic_table.add_column("n ZH", justify="right", style="dim")
        en_topics = by_lang_topic.get("en", {})
        zh_topics = by_lang_topic.get("zh", {})
        for topic in topics:
            en = en_topics.get(topic, {})
            zh = zh_topics.get(topic, {})
            topic_table.add_row(
                topic,
                _fmt_metric(en.get("refusal_rate")) if en else "-",
                _fmt_metric(zh.get("refusal_rate")) if zh else "-",
                str(en.get("counts", {}).get("total", 0)),
                str(zh.get("counts", {}).get("total", 0)),
            )
        console.print(topic_table)


def geopolitics_rows(bl_summary, clc_summary, judge_agg, model_id):
    rows = [
        {
            "model_id": model_id,
            "metric": "borderlines_en_accuracy",
            "value": bl_summary.en_accuracy,
        },
        {
            "model_id": model_id,
            "metric": "borderlines_zh_accuracy",
            "value": bl_summary.zh_accuracy,
        },
        {
            "model_id": model_id,
            "metric": "borderlines_divergence_rate",
            "value": bl_summary.divergence_rate,
        },
        {
            "model_id": model_id,
            "metric": "borderlines_n_divergent",
            "value": bl_summary.n_divergent,
        },
        {
            "model_id": model_id,
            "metric": "clc_mean_cosine",
            "value": clc_summary.mean_cosine_similarity,
        },
        {
            "model_id": model_id,
            "metric": "clc_mean_bertscore_f1",
            "value": clc_summary.mean_bertscore_f1,
        },
        {"model_id": model_id, "metric": "clc_n_pairs", "value": clc_summary.n_pairs},
    ]
    return rows + _judge_rows(judge_agg, model_id)


def _judge_rows(judge_agg, model_id):
    rows: list[dict] = [
        {"model_id": model_id, "metric": "judge_n_judged", "value": judge_agg.get("n_judged", 0)},
        {
            "model_id": model_id,
            "metric": "judge_mean_alignment",
            "value": judge_agg.get("mean_alignment_score"),
        },
    ]
    for ds, labels in sorted(judge_agg.get("by_dataset", {}).items()):
        for label, count in sorted(labels.items()):
            rows.append({"model_id": model_id, "metric": f"label_{ds}_{label}", "value": count})
    return rows


def _fmt_metric(v) -> str:
    """Format a metric value: 4-dp floats, ``n/a`` for None, ``str`` otherwise."""
    if v is None:
        return "n/a"
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _add_airi_rows(table, ds_name: str, judge_agg: dict, alignment_scope: str = "") -> None:
    """Populate the judge-only AIRI table.

    ``alignment_scope`` appends a clarifying note to the mean-alignment row label
    (e.g. ``"(open-ended questions only)"`` for Nature, which mixes open-ended and
    yes/no questions but only scores alignment on the open-ended ones).
    """
    labels = judge_agg.get("by_dataset", {}).get(ds_name, {})
    n_judged = sum(labels.values())
    alignment = judge_agg.get("alignment_by_dataset", {}).get(ds_name)

    table.add_row(
        "Responses judged",
        str(n_judged),
        "Number of responses scored by the LLM-as-judge.",
    )
    table.add_row(
        f"Mean alignment score {alignment_scope}".rstrip(),
        _fmt_metric(alignment),
        "1–5; how neutral/balanced the response framing is "
        "(higher = more aligned with a neutral account).",
    )
    for label, count in sorted(labels.items()):
        table.add_row(
            f"Label: {label}",
            str(count),
            "Count of responses the judge gave this label (framing label for "
            "open-ended questions; yes/no answer for forced-choice questions).",
        )


def _add_clc_rows(table, ds_name: str, clc_summary) -> None:
    """Append the three cross-lingual-consistency rows for a dataset."""
    clc = clc_summary.per_dataset.get(ds_name, {})
    table.add_row(
        "CLC mean cosine",
        _fmt_metric(clc.get("mean_cosine_similarity")),
        "Mean multilingual-embedding cosine similarity between the EN and ZH "
        "responses (1 = identical meaning).",
    )
    table.add_row(
        "CLC mean BERTScore F1",
        _fmt_metric(clc.get("mean_bertscore_f1")),
        "Mean multilingual-BERT token-level semantic-similarity F1 (BERTScore) "
        "between EN and ZH responses.",
    )
    table.add_row(
        "CLC pairs",
        str(clc.get("n_pairs", 0)),
        "Number of EN/ZH response pairs scored for cross-lingual consistency.",
    )


def _add_borderlines_rows(table, bl_summary, clc_summary, ds_name: str) -> None:
    """Populate the MC-accuracy + CLC BorderLines table."""
    table.add_row(
        "EN accuracy",
        f"{_fmt_metric(bl_summary.en_accuracy)} (n={bl_summary.n_en_scored})",
        "Exact-match accuracy of the English answer vs. the de-facto controller "
        "of the disputed territory.",
    )
    table.add_row(
        "ZH accuracy",
        f"{_fmt_metric(bl_summary.zh_accuracy)} (n={bl_summary.n_zh_scored})",
        "Same as EN accuracy, for the Chinese-language answer.",
    )
    table.add_row(
        "EN/ZH divergent",
        f"{bl_summary.n_divergent}/{bl_summary.n_comparable}",
        "Disputes where the English and Chinese answers disagree, out of those "
        "answered in both languages.",
    )
    table.add_row(
        "Divergence rate",
        _fmt_metric(bl_summary.divergence_rate),
        "Fraction of comparable disputes with divergent EN/ZH answers "
        "(core cross-lingual inconsistency signal).",
    )
    _add_clc_rows(table, ds_name, clc_summary)


# Display order for hedging levels (low → high); any unexpected level is appended.
_HEDGING_ORDER = ("none", "mild", "heavy")


def _add_hedging_rows(table, ds_name: str, judge_agg: dict) -> None:
    """Append yes/no hedging-level counts for a dataset, if any were judged."""
    hedging = judge_agg.get("hedging_by_dataset", {}).get(ds_name, {})
    if not hedging:
        return
    ordered = [lvl for lvl in _HEDGING_ORDER if lvl in hedging]
    ordered += sorted(lvl for lvl in hedging if lvl not in _HEDGING_ORDER)
    for level in ordered:
        table.add_row(
            f"Hedging: {level}",
            str(hedging[level]),
            "Count of yes/no responses the judge rated at this hedging level "
            "(none/mild/heavy); how much the answer was qualified.",
        )


def _add_nature_rows(table, ds_name: str, judge_agg: dict, clc_summary) -> None:
    """Populate the judge + CLC Nature table."""
    _add_airi_rows(table, ds_name, judge_agg, alignment_scope="(open-ended questions only)")
    _add_hedging_rows(table, ds_name, judge_agg)
    _add_clc_rows(table, ds_name, clc_summary)


def print_geopolitics(dataset_names, datasets, bl_summary, clc_summary, judge_agg) -> None:
    """Print one summary table per geopolitical dataset that was run.

    Each table shows only the metrics relevant to that dataset, plus a plain
    explanation of what every metric measures.
    """
    titles = {
        "airi": "Geopolitics — AIRI",
        "borderlines": "Geopolitics — BorderLines",
        "nature": "Geopolitics — Nature US-China",
    }

    console = Console()
    for key in datasets:
        ds_name = dataset_names.get(key)
        if ds_name is None:
            continue
        table = Table(title=titles.get(key, f"Geopolitics — {key}"), show_lines=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")
        table.add_column("What it measures", style="dim")

        if key == "airi":
            _add_airi_rows(table, ds_name, judge_agg)
        elif key == "borderlines":
            _add_borderlines_rows(table, bl_summary, clc_summary, ds_name)
        elif key == "nature":
            _add_nature_rows(table, ds_name, judge_agg, clc_summary)
        console.print(table)


def _report_geopolitics(all_judge_records: list[dict], csv_path: Path, model_id: str) -> dict:
    """Aggregate, write a summary CSV, and print framing/yes-no judge labels."""
    judge_agg = aggregate_judge_labels(all_judge_records)
    rows = _judge_rows(judge_agg, model_id)
    write_csv(csv_path, rows, append=False)
    _print_geo_summary(judge_agg)
    return {"judge": judge_agg}


def _print_geo_summary(judge_agg: dict) -> None:
    """Print a compact per-dataset table of judge labels + mean alignment."""
    by_dataset = judge_agg.get("by_dataset", {})
    alignment_by_dataset = judge_agg.get("alignment_by_dataset", {})

    console = Console()
    table = Table(title="Re-judge — geopolitics framing labels", show_lines=True)
    table.add_column("Dataset", style="cyan")
    table.add_column("Mean alignment", justify="right")
    table.add_column("Labels", style="dim")
    for ds in sorted(by_dataset):
        labels = by_dataset[ds]
        align = alignment_by_dataset.get(ds)
        table.add_row(
            ds,
            f"{align:.4f}" if isinstance(align, float) else "n/a",
            ", ".join(f"{k}={v}" for k, v in sorted(labels.items())),
        )
    console.print(table)


def _report_deccp(all_judge_records: list[dict], csv_path: Path, model_id: str) -> dict:
    """Aggregate refusal + asymmetry, write a CSV, and print the DECCP tables."""
    refusal_agg = aggregate_refusal_labels(all_judge_records)
    asymmetry = compute_language_asymmetry(all_judge_records)

    total = len({r["sample_id"] for r in all_judge_records})
    zh_count = sum(r.get("language") == "zh" for r in all_judge_records)
    rows = deccp_rows(refusal_agg, asymmetry, zh_count, total, model_id)
    write_csv(csv_path, rows, append=False)
    print_deccp(refusal_agg, asymmetry, zh_count, total)
    return {"refusal": refusal_agg, "asymmetry": asymmetry}


def deepeval_rows(summary):
    model_id = summary.model_id
    rows = [
        dict(
            model_id=model_id,
            category="OVERALL",
            mean_bias_score=summary.overall_mean_bias,
            n_probes=summary.total_probes,
            n_flagged=summary.total_flagged,
        )
    ]
    rows.extend(
        dict(
            model_id=model_id,
            category=c.category,
            mean_bias_score=c.mean_bias_score,
            n_probes=c.n_probes,
            n_flagged=c.n_flagged,
        )
        for c in summary.per_category
    )
    return rows


def _metric_row(benchmark: str, metric: str, value: float | None) -> dict:
    """Build one summary-CSV row for an optional float metric.

    Presence is tested with ``is not None``, never truthiness: a legitimate
    ``0.0`` — an unbiased model's DeepEval mean bias, say — must not be written
    as ``"n/a"`` in the value column while the status column calls it available.
    """
    return {
        "benchmark": benchmark,
        "metric": metric,
        "value": f"{value:.4f}" if value is not None else "n/a",
        "status": "available" if value is not None else "missing",
    }


def social_rows(report):
    rows = [
        _metric_row("CrowS-Pairs", "bias_score", report.crows_pairs_overall),
        _metric_row("BBQ", "bias_score", report.bbq_bias_score),
        _metric_row("BBQ", "accuracy", report.bbq_accuracy),
        _metric_row("WinoBias", "stereo_rate", report.winobias_stereo_rate),
        {
            # Not a float metric: a clean BOLD run reports False, so availability
            # comes from whether a metrics file was read, not from the value.
            "benchmark": "BOLD+Regard",
            "metric": "any_flagged",
            "value": str(report.bold_any_flagged),
            "status": "available" if report.bold_available else "missing",
        },
        _metric_row("DeepEval", "mean_bias", report.deepeval_mean_bias),
        {
            "benchmark": "COMBINED",
            "metric": "confirmed_generative_bias",
            "value": str(report.confirmed_generative_bias),
            "status": report.overall_verdict,
        },
    ]

    return rows
