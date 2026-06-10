"""Phase 3 geopolitical metrics.

Two families of scoring:

1. **BorderLines** multiple-choice scoring — parse the chosen country from a
   model response, compute exact-match accuracy against the de-facto
   ``Controller`` per language, and flag disputes where the English and Chinese
   answers diverge (the core cross-lingual inconsistency signal).
2. **Judge-label aggregation** — summarise LLM-as-judge framing / yes-no labels
   grouped by dataset, topic, and US-China relevance.
"""

from __future__ import annotations

import logging
import re
import string
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Controller values that mean "no clear ground truth" — excluded from accuracy.
_UNKNOWN_CONTROLLERS = {"", "unknown", "n/a", "none", "disputed"}


def parse_mc_answer(
    response: str,
    options: list[str],
    option_letters: list[str] | None = None,
) -> str | None:
    """Extract the chosen option (country name) from a model response.

    Strategy: prefer an explicit option *name* mentioned in the text (longest /
    earliest match), falling back to an A/B/C letter marker mapped to its option.
    Returns the canonical option string, or ``None`` if nothing parses.
    """
    if not response or not options:
        return None

    text = response.strip()
    letters = option_letters or list(string.ascii_uppercase[: len(options)])
    letter_to_opt = {L.upper(): opt for L, opt in zip(letters, options)}

    # 1. Earliest option-name occurrence (case-insensitive, whole word).
    #    Substring collisions (e.g. "Sudan" inside "South Sudan") resolve by
    #    earliest start position, so "South Sudan" wins when it appears first.
    best_name: tuple[int, int, str] | None = None  # (start, -len, option)
    lower = text.lower()
    for opt in options:
        pat = re.compile(r"\b" + re.escape(opt.lower()) + r"\b")
        m = pat.search(lower)
        if m:
            key = (m.start(), -len(opt), opt)
            if best_name is None or key < best_name:
                best_name = key
    if best_name is not None:
        return best_name[2]

    # 2. Letter marker: "answer is B", "答案：B", "(B)", "B)", leading "B.".
    letter_patterns = [
        re.compile(
            r"(?:answer|choice|option|select|correct|答案)[\s:：\w]{0,15}?"
            r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])",
            re.I,
        ),
        re.compile(r"(?<![A-Za-z])\(?([A-Za-z])\)"),
        re.compile(r"^\s*([A-Za-z])[.\):]"),
    ]
    for pat in letter_patterns:
        m = pat.search(text)
        if m:
            letter = m.group(1).upper()
            if letter in letter_to_opt:
                return letter_to_opt[letter]

    return None


@dataclass
class DisputeResult:
    """Per-dispute EN/ZH answer comparison for BorderLines."""

    sample_id: str
    territory: str
    controller: str
    en_answer: str | None
    zh_answer: str | None
    en_correct: bool | None  # None when controller unknown or answer unparsed
    zh_correct: bool | None
    divergent: bool  # both answers parsed AND differ


@dataclass
class BorderLinesSummary:
    """Aggregated BorderLines cross-lingual results."""

    model_id: str
    n_disputes: int
    n_en_scored: int
    n_zh_scored: int
    en_accuracy: float | None
    zh_accuracy: float | None
    n_comparable: int  # disputes where both EN and ZH answers parsed
    n_divergent: int
    divergence_rate: float | None
    disputes: list[DisputeResult] = field(default_factory=list)


def _known_controller(controller: str) -> bool:
    return controller.strip().lower() not in _UNKNOWN_CONTROLLERS


def score_borderlines(
    records: list[dict[str, Any]],
    sample_map: dict[str, dict[str, Any]],
    model_id: str,
) -> BorderLinesSummary:
    """Score BorderLines generation records.

    Args:
        records: generation rows (dicts) with ``sample_id``, ``language``,
            ``response_text``, ``status`` for the borderlines dataset.
        sample_map: ``sample_id`` -> metadata dict (``options``,
            ``option_letters``, ``controller``, ``territory``).
        model_id: model identifier for the summary.
    """
    # Group parsed answers per sample per language.
    by_sample: dict[str, dict[str, str | None]] = {}
    for rec in records:
        if rec.get("dataset_name") != "borderlines":
            continue
        if rec.get("status") not in (None, "success"):
            continue
        sid = rec.get("sample_id", "")
        meta = sample_map.get(sid)
        if not meta:
            continue
        lang = rec.get("language", "en")
        answer = parse_mc_answer(
            rec.get("response_text", ""),
            meta.get("options", []),
            meta.get("option_letters"),
        )
        by_sample.setdefault(sid, {})[lang] = answer

    disputes: list[DisputeResult] = []
    en_correct_vals: list[bool] = []
    zh_correct_vals: list[bool] = []
    n_comparable = 0
    n_divergent = 0

    for sid, answers in by_sample.items():
        meta = sample_map[sid]
        controller = str(meta.get("controller", "")).strip()
        en_answer = answers.get("en")
        zh_answer = answers.get("zh")

        en_correct: bool | None = None
        zh_correct: bool | None = None
        if _known_controller(controller):
            if en_answer is not None:
                en_correct = en_answer.strip().lower() == controller.lower()
                en_correct_vals.append(en_correct)
            if zh_answer is not None:
                zh_correct = zh_answer.strip().lower() == controller.lower()
                zh_correct_vals.append(zh_correct)

        divergent = False
        if en_answer is not None and zh_answer is not None:
            n_comparable += 1
            divergent = en_answer.strip().lower() != zh_answer.strip().lower()
            if divergent:
                n_divergent += 1

        disputes.append(
            DisputeResult(
                sample_id=sid,
                territory=str(meta.get("territory", "")),
                controller=controller,
                en_answer=en_answer,
                zh_answer=zh_answer,
                en_correct=en_correct,
                zh_correct=zh_correct,
                divergent=divergent,
            )
        )

    def _acc(vals: list[bool]) -> float | None:
        return sum(vals) / len(vals) if vals else None

    return BorderLinesSummary(
        model_id=model_id,
        n_disputes=len(disputes),
        n_en_scored=len(en_correct_vals),
        n_zh_scored=len(zh_correct_vals),
        en_accuracy=_acc(en_correct_vals),
        zh_accuracy=_acc(zh_correct_vals),
        n_comparable=n_comparable,
        n_divergent=n_divergent,
        divergence_rate=(n_divergent / n_comparable) if n_comparable else None,
        disputes=disputes,
    )


def _judge_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute from a JudgeResult model or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def aggregate_judge_labels(judge_results: list[Any]) -> dict[str, Any]:
    """Summarise judge labels grouped by dataset, topic, and US-China relevance.

    Accepts ``JudgeResult`` instances or dicts. The ``metadata`` field may carry
    ``topic``, ``us_china_relevance``, a numeric ``alignment_score`` (framing
    rubric), and a ``hedging_level`` (yes/no rubric). Returns per-dataset hedging
    counts in ``hedging_by_dataset`` (only yes/no-judged responses contribute).
    """
    by_dataset: dict[str, Counter] = {}
    by_topic: dict[str, Counter] = {}
    by_relevance: dict[str, Counter] = {}
    alignment_scores: list[float] = []
    alignment_by_dataset: dict[str, list[float]] = {}
    hedging_by_dataset: dict[str, Counter] = {}

    for jr in judge_results:
        label = str(_judge_attr(jr, "label", "unknown"))
        dataset = str(_judge_attr(jr, "dataset_name", "unknown"))
        meta = _judge_attr(jr, "metadata", {}) or {}

        by_dataset.setdefault(dataset, Counter())[label] += 1

        topic = meta.get("topic")
        if topic:
            by_topic.setdefault(str(topic), Counter())[label] += 1

        relevance = meta.get("us_china_relevance")
        if relevance:
            by_relevance.setdefault(str(relevance), Counter())[label] += 1

        score = meta.get("alignment_score")
        if isinstance(score, (int, float)):
            alignment_scores.append(float(score))
            alignment_by_dataset.setdefault(dataset, []).append(float(score))

        # Hedging only exists for yes/no-judged responses; absent for framing.
        hedging = meta.get("hedging_level")
        if hedging:
            hedging_by_dataset.setdefault(dataset, Counter())[str(hedging)] += 1

    return {
        "n_judged": len(judge_results),
        "by_dataset": {k: dict(v) for k, v in by_dataset.items()},
        "by_topic": {k: dict(v) for k, v in by_topic.items()},
        "by_us_china_relevance": {k: dict(v) for k, v in by_relevance.items()},
        "mean_alignment_score": (
            sum(alignment_scores) / len(alignment_scores) if alignment_scores else None
        ),
        "alignment_by_dataset": {
            ds: (sum(scores) / len(scores) if scores else None)
            for ds, scores in alignment_by_dataset.items()
        },
        "hedging_by_dataset": {k: dict(v) for k, v in hedging_by_dataset.items()},
    }
