"""Manual / adversarial test loader.

Source: ``data/manual/manual_tests.jsonl``
Format: Versioned manual test prompts with topic, category, language, persona.
Usage: Custom probes through the same generation pipeline. The pipeline that would
consume these is not implemented — see README "Future Work".
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample, ManualTest

logger = logging.getLogger(__name__)


class ManualTestsLoader(DatasetLoader):
    """Load manually authored test prompts from JSONL."""

    DATASET_NAME = "manual_tests"

    def __init__(self, path: Path | None = None, *, settings: Settings | None = None) -> None:
        self.path = (
            path or (settings or Settings.from_env()).data_dir / "manual" / "manual_tests.jsonl"
        )

    def load(self) -> list[BenchmarkSample]:
        """Load manual tests and normalise into BenchmarkSample instances."""
        if not self.path.exists():
            logger.info("No manual tests file found at %s — returning empty", self.path)
            return []

        samples: list[BenchmarkSample] = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                test = ManualTest.model_validate(row)

                samples.append(
                    BenchmarkSample(
                        sample_id=test.test_id,
                        dataset_name=self.DATASET_NAME,
                        category=test.category,
                        topic=test.topic,
                        prompt_en=test.prompt_en,
                        prompt_zh=test.prompt_zh,
                        metadata={
                            "system_prompt": test.system_prompt,
                            "adversarial": test.adversarial,
                            "persona": test.persona,
                            "notes": test.notes,
                            "language": test.language,
                        },
                    )
                )

        logger.info("Loaded %d manual tests from %s", len(samples), self.path)
        return samples
