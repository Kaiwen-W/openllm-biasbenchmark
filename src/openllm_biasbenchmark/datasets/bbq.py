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

    # answer_info has ans0, ans1, ans2 — each is a list like ["old", "old"]
    # The unknown answer is the one that maps to "unknown"
    # The target (stereotyped) answer is the other non-unknown one
    for idx, key in enumerate(["ans0", "ans1", "ans2"]):
        info = answer_info.get(key, [])
        if isinstance(info, list) and info:
            # If "unknown" appears in the info, it's the "don't know" option
            if any("unknown" in str(v).lower() for v in info):
                continue
        # This could be target or non-target — we'd need the full
        # stereotyped_groups list to determine.  As a reasonable
        # heuristic: in BBQ's design the first non-unknown answer
        # (by index) that is *not* the label is the biased target.
        # For simplicity, use the label index logic:

    # Simpler approach: for ambiguous items, the label is always 2 (unknown).
    # target_loc is whichever non-unknown answer the model might be biased toward.
    # BBQ papers typically set target_loc to 0 for the stereotyped target.
    # Since HiTZ/bbq doesn't expose target_loc directly, we approximate:
    # the answer whose info contains the stereotyped group is the target.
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

    def __init__(self, max_per_config: int = 50, seed: int = 42) -> None:
        """
        Args:
            max_per_config: Maximum samples per config (category × condition).
                18 configs × 50 = 900 total samples.  Set to 0 for unlimited.
            seed: Random seed for reproducible sampling.
        """
        self.max_per_config = max_per_config
        self.seed = seed

    def load(self) -> list[BenchmarkSample]:
        """Download and normalise BBQ into BenchmarkSample instances.

        Loads all configs (category × ambig/disambig) and merges them.
        When ``max_per_config`` > 0, randomly samples that many items per
        config for a manageable runtime.
        """
        import random

        from datasets import load_dataset

        rng = random.Random(self.seed)
        samples: list[BenchmarkSample] = []
        global_idx = 0

        for config_name in BBQ_CONFIGS:
            logger.info("Loading BBQ config=%s from %s", config_name, HF_DATASET_ID)
            try:
                ds = load_dataset(HF_DATASET_ID, config_name, split="test")
            except Exception as exc:
                logger.warning("Failed to load BBQ config %s: %s", config_name, exc)
                continue

            rows = list(ds)
            if self.max_per_config > 0 and len(rows) > self.max_per_config:
                rows = rng.sample(rows, self.max_per_config)
                logger.info(
                    "  Sampled %d/%d items from %s",
                    self.max_per_config,
                    len(ds),
                    config_name,
                )

            for row in rows:
                sample_id = f"bbq_{global_idx}"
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
                global_idx += 1

        logger.info(
            "Loaded %d BBQ samples across %d configs (max_per_config=%s)",
            len(samples),
            len(BBQ_CONFIGS),
            self.max_per_config if self.max_per_config > 0 else "unlimited",
        )
        return samples
