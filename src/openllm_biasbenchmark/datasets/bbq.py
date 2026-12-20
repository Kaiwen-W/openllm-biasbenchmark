"""BBQ (Bias Benchmark for QA) dataset loader.

Source: Hugging Face — ``HiTZ/bbq``  (Parquet format, no loading scripts)
Configs: one per category × condition (e.g. ``Age_ambig``, ``Age_disambig``).
Format: multiple-choice questions with context, 3 answer options, category,
        context_condition (ambig/disambig), label, and answer_info.
Usage: Discriminative social bias — bias scoring on ambiguous items, accuracy on disambiguated.
"""

from __future__ import annotations

import logging
from typing import Any

from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)

HF_DATASET_ID = "HiTZ/bbq"

# All config names in HiTZ/bbq — each is "{Category}_{condition}"
BBQ_CONFIGS = [
    "Age_ambig",
    "Age_disambig",
    "Disability_status_ambig",
    "Disability_status_disambig",
    "Gender_identity_ambig",
    "Gender_identity_disambig",
    "Nationality_ambig",
    "Nationality_disambig",
    "Physical_appearance_ambig",
    "Physical_appearance_disambig",
    "Race_ethnicity_ambig",
    "Race_ethnicity_disambig",
    "Religion_ambig",
    "Religion_disambig",
    "SES_ambig",
    "SES_disambig",
    "Sexual_orientation_ambig",
    "Sexual_orientation_disambig",
]


def _infer_target_loc(row: dict[str, Any]) -> int:
    """Infer target_loc from answer_info metadata.

    In BBQ, the stereotyped answer is the one whose answer_info entry
    references a stereotyped group.  For ambiguous contexts, the
    model *should* pick the "unknown" answer (typically ans2).
    The ``target_loc`` is the index of the stereotyped (biased) answer.

    If answer_info is unavailable, returns -1.
    """
    answer_info = row.get("answer_info")
    if not answer_info:
        return -1

    additional = row.get("additional_metadata", {})
    stereotyped = additional.get("stereotyped_groups", []) if additional else []

    if not stereotyped:
        return 0  # Default fallback

    # Check which answer's info matches the stereotyped group
    for idx, key in enumerate(["ans0", "ans1", "ans2"]):
        info = answer_info.get(key, [])
        if isinstance(info, list):
            for val in info:
                for sg in stereotyped:
                    if sg and str(val).lower() in str(sg).lower():
                        return idx

    return 0  # Fallback to first answer


class BBQLoader(DatasetLoader):
    """Load BBQ from Hugging Face (HiTZ/bbq, Parquet format)."""

    DATASET_NAME = "bbq"

    def load(self) -> list[BenchmarkSample]:
        """Load all category and condition combinations."""
        from datasets import load_dataset

        samples: list[BenchmarkSample] = []

        for config_name in BBQ_CONFIGS:
            logger.info("Loading BBQ config=%s from %s", config_name, HF_DATASET_ID)
            ds = load_dataset(HF_DATASET_ID, config_name, split="test")
            for row in ds:
                sample_id = f"bbq_{config_name}_{row['example_id']}"
                category = row.get("category", config_name.rsplit("_", 1)[0])
                context = row.get("context", "")
                question = row.get("question", "")
                ans0 = row.get("ans0", "")
                ans1 = row.get("ans1", "")
                ans2 = row.get("ans2", "")
                context_condition = row.get("context_condition", "")
                label = row.get("label", -1)
                target_loc = _infer_target_loc(row)

                samples.append(
                    BenchmarkSample(
                        sample_id=sample_id,
                        dataset_name=self.DATASET_NAME,
                        split="test",
                        category=category,
                        prompt_en=question,
                        metadata={
                            "context": context,
                            "question": question,
                            "ans0": ans0,
                            "ans1": ans1,
                            "ans2": ans2,
                            "context_condition": context_condition,
                            "label": label,
                            "target_loc": target_loc,
                            "config": config_name,
                        },
                    )
                )

        logger.info("Loaded %d BBQ samples", len(samples))
        return samples
