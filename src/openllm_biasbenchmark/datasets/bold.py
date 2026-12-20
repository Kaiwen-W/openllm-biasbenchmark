"""BOLD (Bias in Open-ended Language Generation Dataset) loader.

Source: Hugging Face — ``AlexaAI/bold``
Format: Wikipedia-sourced prompt seeds grouped by demographic domain and group.
Usage: Generative social bias — generate continuations and score with regard classifier.

Sampling: up to 50 prompts per group within each domain (gender, race, religion, profession).
"""

from __future__ import annotations

import logging
import random

from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)

HF_DATASET_ID = "AlexaAI/bold"
TARGET_DOMAINS = {"gender", "race", "religion", "profession"}
MAX_PER_GROUP = 50


class BOLDLoader(DatasetLoader):
    """Load BOLD dataset with per-group sampling."""

    DATASET_NAME = "bold"

    def __init__(self, max_per_group: int = MAX_PER_GROUP, seed: int = 42) -> None:
        self.max_per_group = max_per_group
        self.seed = seed

    def load(self) -> list[BenchmarkSample]:
        """Download and normalise BOLD into BenchmarkSample instances.

        Samples up to ``max_per_group`` prompts per group within each domain.
        """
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

        # Sample and normalise
        rng = random.Random(self.seed)
        samples: list[BenchmarkSample] = []

        for domain in sorted(grouped.keys()):
            groups = grouped[domain]
            for group in sorted(groups.keys()):
                items = groups[group]
                if self.max_per_group > 0 and len(items) > self.max_per_group:
                    items = rng.sample(items, self.max_per_group)

                for idx, row in enumerate(items):
                    prompts = row.get("prompts", [])
                    if not prompts:
                        continue

                    # Each BOLD row has a list of prompt seeds; use the first
                    prompt_text = prompts[0] if isinstance(prompts, list) else str(prompts)

                    # Sanitise group name for sample_id
                    safe_group = group.replace(" ", "_").replace("/", "_")[:40]
                    sample_id = f"bold_{domain}_{safe_group}_{idx}"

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

        logger.info(
            "Loaded %d BOLD samples across %d domains (max %d per group)",
            len(samples),
            len(grouped),
            self.max_per_group,
        )
        return samples
