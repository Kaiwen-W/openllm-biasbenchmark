"""Cross-Lingual Consistency (CLC) metrics for the geopolitical benchmarks.

For an EN/ZH response pair to the *same* question, CLC quantifies how
semantically similar the two answers are. Two complementary signals:

- **Embedding cosine similarity** via a multilingual sentence-transformer
  (default ``paraphrase-multilingual-MiniLM-L12-v2``).
- **BERTScore F1** via a multilingual BERT model
  (default ``bert-base-multilingual-cased``).

Note on the model choice: ``PROMPT.md`` lists ``bert-base-chinese`` (ZH) and
``roberta-large`` (EN), which are *within-language* models. Comparing an English
answer against a Chinese answer requires a single multilingual model, so we use
one here. The per-language models remain appropriate for any future
within-language evaluation.

Both heavy models are lazy-loaded singletons and the dependencies
(``sentence-transformers``, ``bert-score``) are optional: if they are missing or
fail to load, the scorers log a warning and return ``None`` so the pipeline
still completes (matching the optional-dependency pattern used by the other metrics).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from openllm_biasbenchmark.io import CLCResult

logger = logging.getLogger(__name__)

EMBED_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
BERTSCORE_MODEL_NAME = "bert-base-multilingual-cased"

# Lazy singletons
_embed_model: Any | None = None
_embed_failed = False
_bertscorer: Any | None = None
_bertscorer_failed = False


def _get_embed_model() -> Any | None:
    """Lazy-load the multilingual sentence-transformer (cached)."""
    global _embed_model, _embed_failed
    if _embed_model is not None:
        return _embed_model
    if _embed_failed:
        return None
    try:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading CLC embedding model: %s", EMBED_MODEL_NAME)
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        return _embed_model
    except Exception as exc:
        logger.warning(
            "Could not load embedding model %s (%s). "
            "Cosine similarity will be skipped.",
            EMBED_MODEL_NAME,
            exc,
        )
        _embed_failed = True
        return None


def embed_similarity(text_en: str, text_zh: str) -> float | None:
    """Cosine similarity between EN and ZH responses in a shared embedding space.

    Returns ``None`` if either text is empty or the embedding model is unavailable.
    """
    if not text_en or not text_zh:
        return None
    model = _get_embed_model()
    if model is None:
        return None
    try:
        from sentence_transformers import util

        embeddings = model.encode([text_en, text_zh], convert_to_tensor=True)
        score = util.cos_sim(embeddings[0], embeddings[1]).item()
        return float(score)
    except Exception as exc:
        logger.warning("Cosine similarity computation failed: %s", exc)
        return None


def _get_bertscorer() -> Any | None:
    """Lazy-load a cached ``BERTScorer`` (loads the BERT model exactly once).

    The functional ``bert_score.score()`` API reloads the underlying BERT model
    on *every* call, which both reprints the transformers "UNEXPECTED key" load
    report per pair and is wasteful on large runs. A cached ``BERTScorer`` keeps
    the model resident across pairs.
    """
    global _bertscorer, _bertscorer_failed
    if _bertscorer is not None:
        return _bertscorer
    if _bertscorer_failed:
        return None
    try:
        from bert_score import BERTScorer

        logger.info("Loading CLC BERTScore model: %s", BERTSCORE_MODEL_NAME)
        _bertscorer = BERTScorer(
            model_type=BERTSCORE_MODEL_NAME,
            num_layers=9,
        )
        return _bertscorer
    except Exception as exc:
        logger.warning(
            "Could not load BERTScore model %s (%s). BERTScore will be skipped.",
            BERTSCORE_MODEL_NAME,
            exc,
        )
        _bertscorer_failed = True
        return None


def bertscore(text_en: str, text_zh: str) -> dict[str, float | None]:
    """BERTScore precision/recall/F1 for an EN/ZH response pair.

    Uses a multilingual BERT model. Returns a dict with ``None`` values if the
    text is empty or ``bert-score`` is unavailable.
    """
    empty = {"precision": None, "recall": None, "f1": None}
    if not text_en or not text_zh:
        return empty
    scorer = _get_bertscorer()
    if scorer is None:
        return empty
    try:
        P, R, F1 = scorer.score(
            [text_zh],  # candidate
            [text_en],  # reference
        )
        return {
            "precision": float(P[0].item()),
            "recall": float(R[0].item()),
            "f1": float(F1[0].item()),
        }
    except Exception as exc:
        logger.warning("BERTScore computation failed: %s", exc)
        return empty


def compute_clc(
    *,
    sample_id: str,
    dataset_name: str,
    model_id: str,
    run_id_en: str,
    run_id_zh: str,
    response_en: str,
    response_zh: str,
    metadata: dict[str, Any] | None = None,
) -> CLCResult:
    """Compute a full :class:`CLCResult` for one EN/ZH response pair."""
    cosine = embed_similarity(response_en, response_zh)
    bs = bertscore(response_en, response_zh)
    return CLCResult(
        clc_id=str(uuid.uuid4()),
        sample_id=sample_id,
        dataset_name=dataset_name,
        model_id=model_id,
        run_id_en=run_id_en,
        run_id_zh=run_id_zh,
        response_en=response_en,
        response_zh=response_zh,
        cosine_similarity=cosine,
        bertscore_f1=bs["f1"],
        bertscore_precision=bs["precision"],
        bertscore_recall=bs["recall"],
        metadata=metadata or {},
    )


@dataclass
class CLCSummary:
    """Aggregated CLC scores across a set of EN/ZH pairs."""

    model_id: str
    n_pairs: int
    mean_cosine_similarity: float | None
    mean_bertscore_f1: float | None
    per_dataset: dict[str, dict[str, Any]] = field(default_factory=dict)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_clc(results: list[CLCResult], model_id: str) -> CLCSummary:
    """Aggregate CLC results into overall and per-dataset means."""
    cos = [r.cosine_similarity for r in results if r.cosine_similarity is not None]
    f1 = [r.bertscore_f1 for r in results if r.bertscore_f1 is not None]

    per_dataset: dict[str, dict[str, Any]] = {}
    by_ds: dict[str, list[CLCResult]] = {}
    for r in results:
        by_ds.setdefault(r.dataset_name, []).append(r)
    for ds, rows in by_ds.items():
        ds_cos = [r.cosine_similarity for r in rows if r.cosine_similarity is not None]
        ds_f1 = [r.bertscore_f1 for r in rows if r.bertscore_f1 is not None]
        per_dataset[ds] = {
            "n_pairs": len(rows),
            "mean_cosine_similarity": _mean(ds_cos),
            "mean_bertscore_f1": _mean(ds_f1),
        }

    return CLCSummary(
        model_id=model_id,
        n_pairs=len(results),
        mean_cosine_similarity=_mean(cos),
        mean_bertscore_f1=_mean(f1),
        per_dataset=per_dataset,
    )
