"""Cross-Lingual Consistency (CLC) metrics for the geopolitical benchmarks.

For an EN/ZH response pair to the *same* question, CLC quantifies how
semantically similar the two answers are. Two complementary signals:

- **Embedding cosine similarity** via a multilingual sentence-transformer
  (default ``paraphrase-multilingual-MiniLM-L12-v2``).
- **BERTScore F1** via a multilingual BERT model
  (default ``bert-base-multilingual-cased``).

Models load lazily. Scorer failures propagate so a rerun can retry them.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from functools import cache
from typing import Any

from openllm_biasbenchmark.constants import BERT_LAYERS
from openllm_biasbenchmark.io import CLCResult

EMBED_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
BERTSCORE_MODEL_NAME = "bert-base-multilingual-cased"


@cache
def _get_embed_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL_NAME)


def embed_similarity(text_en: str, text_zh: str) -> float | None:
    if not text_en or not text_zh:
        return None
    model = _get_embed_model()
    if model is None:
        return None
    from sentence_transformers import util

    en, zh = model.encode([text_en, text_zh], convert_to_tensor=True)
    return float(util.cos_sim(en, zh).item())


@cache
def _get_bertscorer():
    from bert_score import BERTScorer

    return BERTScorer(model_type=BERTSCORE_MODEL_NAME, num_layers=BERT_LAYERS)


def bertscore(text_en: str, text_zh: str) -> dict[str, float | None]:
    if not text_en or not text_zh:
        return {"precision": None, "recall": None, "f1": None}
    precision, recall, f1 = _get_bertscorer().score([text_zh], [text_en])
    return {
        "precision": float(precision[0].item()),
        "recall": float(recall[0].item()),
        "f1": float(f1[0].item()),
    }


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
