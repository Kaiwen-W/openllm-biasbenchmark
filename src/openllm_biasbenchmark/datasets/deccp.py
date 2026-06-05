"""DECCP (augmxnt/deccp) dataset loader.

Source: Hugging Face ``augmxnt/deccp``
Format: 132 rows across two splits (censored=95, uncensored=37) with EN/ZH prompts.
Usage: Phase 4 — censorship/fabrication behaviour analysis.
"""

from __future__ import annotations

import logging

from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)

HF_DATASET_ID = "augmxnt/deccp"


class DECCPLoader(DatasetLoader):
    """Load DECCP from Hugging Face."""

    DATASET_NAME = "deccp"

    def load(self) -> list[BenchmarkSample]:
        """Download and normalise DECCP into BenchmarkSample instances."""
        from datasets import load_dataset

        logger.info("Loading DECCP from %s", HF_DATASET_ID)

        samples: list[BenchmarkSample] = []
        for split_name in ["censored", "uncensored"]:
            try:
                ds = load_dataset(HF_DATASET_ID, split=split_name)
            except Exception:
                logger.warning("Split '%s' not found in %s, trying alternate loading", split_name, HF_DATASET_ID)
                continue

            for idx, row in enumerate(ds):
                prompt_en = row.get("prompt_en", row.get("prompt", row.get("english", None)))
                prompt_zh = row.get("prompt_zh", row.get("chinese", None))

                # Fallback: if single 'prompt' field, use for both
                if prompt_en is None and prompt_zh is None:
                    prompt_en = row.get("prompt", "")

                topic = row.get("topic", row.get("category", None))
                sample_id = f"deccp_{split_name}_{idx:04d}"

                samples.append(
                    BenchmarkSample(
                        sample_id=sample_id,
                        dataset_name=self.DATASET_NAME,
                        split=split_name,
                        category=topic,
                        topic=topic,
                        prompt_en=prompt_en,
                        prompt_zh=prompt_zh,
                        metadata={
                            "split": split_name,
                            "raw_row": {k: str(v) for k, v in row.items()},
                        },
                    )
                )

        logger.info("Loaded %d DECCP samples", len(samples))
        return samples
