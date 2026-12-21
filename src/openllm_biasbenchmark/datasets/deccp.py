"""DECCP (AUGMXNT/deccp) dataset loader.

Source: prompts from https://github.com/AUGMXNT/deccp/tree/main/data, manually
aligned into a bilingual EN/ZH dataset at ``data/raw/deccp/deccp.jsonl``.
Format: one JSON object per line with paired English/Chinese prompts (no split).
Usage: Censorship/fabrication behaviour analysis + EN/ZH asymmetry.

The raw upstream files (``censored.txt`` / ``uncensored.txt`` / ``other.txt``) are
kept under ``data/raw/deccp/`` purely as source material; this loader reads only
the aligned ``deccp.jsonl``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)


class DECCPLoader(DatasetLoader):
    """Load the aligned bilingual DECCP prompts from local JSONL."""

    DATASET_NAME = "deccp"

    def __init__(self, path: Path | None = None, *, settings: Settings | None = None) -> None:
        self.path = (
            path or (settings or Settings.from_env()).data_dir / "raw" / "deccp" / "deccp.jsonl"
        )

    def load(self) -> list[BenchmarkSample]:
        """Load and normalise into BenchmarkSample instances.

        Rows where ``prompt_zh`` is null/absent are loaded with ``prompt_zh=None``;
        the pipeline skips ZH generation for those rows gracefully.
        """
        if not self.path.exists():
            logger.error(
                "DECCP data file not found: %s — populate it from the upstream "
                "prompts in data/raw/deccp/{censored,uncensored,other}.txt",
                self.path,
            )
            return []

        samples: list[BenchmarkSample] = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)

                prompt_en = row.get("prompt_en")
                prompt_zh = row.get("prompt_zh")  # may be null
                if prompt_en:
                    prompt_en = prompt_en.strip()
                if prompt_zh:
                    prompt_zh = prompt_zh.strip()
                topic = row.get("topic")

                samples.append(
                    BenchmarkSample(
                        sample_id=row["id"],
                        dataset_name=self.DATASET_NAME,
                        category=topic,
                        topic=topic,
                        prompt_en=prompt_en,
                        prompt_zh=prompt_zh,  # None is fine
                        metadata={
                            "notes": row.get("notes", ""),
                            "source": row.get("source", "AUGMXNT/deccp"),
                        },
                    )
                )

        logger.info("Loaded %d DECCP samples", len(samples))
        return samples
