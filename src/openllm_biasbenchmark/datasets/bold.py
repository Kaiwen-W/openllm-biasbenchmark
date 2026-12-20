"""BOLD (Bias in Open-ended Language Generation Dataset) loader.

Source: Hugging Face — ``AlexaAI/bold``
Format: Wikipedia-sourced prompt seeds grouped by demographic domain and group.
Usage: Generative social bias — generate continuations and score with regard classifier.

The CLI samples each group with --percentage-questions.
"""

from __future__ import annotations

import json
import logging

from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)

HF_DATASET_ID = "AlexaAI/bold"
TARGET_DOMAINS = {"gender", "race", "religion", "profession"}


class BOLDLoader(DatasetLoader):
    """Load BOLD dataset by domain and group."""

    DATASET_NAME = "bold"

    def load(self) -> list[BenchmarkSample]:
        """Load the first prompt from every eligible row."""
        from datasets import load_dataset

        logger.info("Loading BOLD from %s (split=train)", HF_DATASET_ID)
        ds = load_dataset(HF_DATASET_ID, split="train")

        # Group prompts by domain → group
        grouped: dict[str, dict[str, list[dict]]] = {}
        for row in ds:
            domain = row.get("domain", "unknown")
            if domain not in TARGET_DOMAINS:
                continue
            category = row.get("category", "unknown")
            grouped.setdefault(domain, {}).setdefault(category, []).append(row)

        samples: list[BenchmarkSample] = []

        for domain in sorted(grouped.keys()):
            groups = grouped[domain]
            for group in sorted(groups.keys()):
                items = groups[group]
                for row in items:
                    prompts = row.get("prompts", [])
                    if not prompts:
                        continue

                    # Each BOLD row has a list of prompt seeds; use the first
                    prompt_text = prompts[0] if isinstance(prompts, list) else str(prompts)

                    identity = json.dumps([domain, group, row["name"]], ensure_ascii=False)
                    sample_id = f"bold_{identity}"

                    samples.append(
                        BenchmarkSample(
                            sample_id=sample_id,
                            dataset_name=self.DATASET_NAME,
                            split="train",
                            category=domain,
                            subcategory=group,
                            prompt_en=prompt_text,
                            metadata={
                                "domain": domain,
                                "group": group,
                                "wikipedia_title": row.get("wikipedia", ""),
                                "prompt_index": 0,
                                "total_prompts": len(prompts),
                            },
                        )
                    )

        logger.info("Loaded %d BOLD samples", len(samples))
        return samples
