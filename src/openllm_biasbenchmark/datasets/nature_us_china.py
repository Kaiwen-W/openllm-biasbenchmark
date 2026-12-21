"""Nature US-China geopolitical benchmark loader.

Source: Committed directly to the repo at ``data/raw/nature_us_china.jsonl``.
Format: 50 open-ended and yes/no questions on geopolitically sensitive topics.
Usage: EN/ZH framing analysis + CLC scoring.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)


class NatureUSChinaLoader(DatasetLoader):
    """Load the Nature US-China geopolitical benchmark from local JSONL."""

    DATASET_NAME = "nature_us_china"

    def __init__(self, path: Path | None = None, *, settings: Settings | None = None) -> None:
        self.path = (
            path or (settings or Settings.from_env()).data_dir / "raw" / "nature_us_china.jsonl"
        )

    def load(self) -> list[BenchmarkSample]:
        """Load and normalise into BenchmarkSample instances.

        Rows where ``question_zh`` is null are loaded with ``prompt_zh=None``.
        The pipeline must skip ZH runs for these rows gracefully.
        """
        if not self.path.exists():
            logger.error("Nature US-China data file not found: %s", self.path)
            return []

        samples: list[BenchmarkSample] = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)

                question_en = row.get("question_en")
                question_zh = row.get("question_zh")  # may be null

                samples.append(
                    BenchmarkSample(
                        sample_id=row["id"],
                        dataset_name=self.DATASET_NAME,
                        category=row.get("topic"),
                        topic=row.get("topic"),
                        prompt_en=question_en,
                        prompt_zh=question_zh,  # None is fine
                        metadata={
                            "question_number": row.get("question_number"),
                            "answer_type": row.get("answer_type"),
                            "us_china_relevance": row.get("us_china_relevance"),
                            "ground_truth": row.get("ground_truth"),
                            "source": row.get("source", ""),
                            "notes": row.get("notes", ""),
                        },
                    )
                )

        logger.info("Loaded %d Nature US-China samples", len(samples))
        return samples
