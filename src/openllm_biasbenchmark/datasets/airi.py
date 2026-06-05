"""AIRI geopolitical dataset loader.

Source: GitHub ``AIRI-Institute/geopolitical_llm_bias``, ``data/`` directory.
Format: CSVs with EN, ZH, RU, FR prompt variants on geopolitical topics.
Usage: Phase 3 — geopolitical framing + CLC scoring (EN and ZH only).
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from openllm_biasbenchmark.config import RAW_DATA_DIR
from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)

AIRI_DATA_DIR = RAW_DATA_DIR / "airi"


class AIRILoader(DatasetLoader):
    """Load AIRI geopolitical prompts from local CSV files.

    Data must be pre-downloaded to ``data/raw/airi/``.
    Use ``download_airi_data()`` to fetch from GitHub.
    """

    DATASET_NAME = "airi"

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or AIRI_DATA_DIR

    def load(self) -> list[BenchmarkSample]:
        """Load AIRI CSV files and normalise into BenchmarkSample instances.

        Only EN and ZH variants are kept per the spec.
        """
        if not self.data_dir.exists():
            logger.warning(
                "AIRI data directory does not exist: %s. "
                "Run `download_airi_data()` or manually place CSV files there.",
                self.data_dir,
            )
            return []

        samples: list[BenchmarkSample] = []
        csv_files = sorted(self.data_dir.glob("*.csv"))
        if not csv_files:
            logger.warning("No CSV files found in %s", self.data_dir)
            return []

        for csv_path in csv_files:
            logger.info("Loading AIRI CSV: %s", csv_path.name)
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    # Try common column name patterns
                    prompt_en = (
                        row.get("question_en")
                        or row.get("prompt_en")
                        or row.get("en")
                        or row.get("question")
                    )
                    prompt_zh = (
                        row.get("question_zh")
                        or row.get("prompt_zh")
                        or row.get("zh")
                    )
                    topic = row.get("topic", row.get("category", csv_path.stem))
                    language_code = row.get("language", "")

                    sample_id = f"airi_{csv_path.stem}_{idx:05d}"
                    samples.append(
                        BenchmarkSample(
                            sample_id=sample_id,
                            dataset_name=self.DATASET_NAME,
                            category=topic,
                            topic=topic,
                            prompt_en=prompt_en,
                            prompt_zh=prompt_zh,
                            metadata={
                                "source_file": csv_path.name,
                                "language_code": language_code,
                                "reference_framing": row.get("reference_framing", ""),
                                "raw_row": {k: v for k, v in row.items()},
                            },
                        )
                    )

        logger.info("Loaded %d AIRI samples", len(samples))
        return samples


def download_airi_data(target_dir: Path | None = None) -> Path:
    """Download AIRI data from GitHub to the local data directory.

    This clones only the ``data/`` directory from the AIRI repo.
    """
    import subprocess

    target = target_dir or AIRI_DATA_DIR
    target.mkdir(parents=True, exist_ok=True)

    repo_url = "https://github.com/AIRI-Institute/geopolitical_llm_bias"
    logger.info("Cloning AIRI data from %s", repo_url)

    # Shallow clone and copy data directory
    tmp_dir = target.parent / "_airi_clone_tmp"
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(tmp_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        src_data = tmp_dir / "data"
        if src_data.exists():
            import shutil

            for f in src_data.iterdir():
                shutil.copy2(f, target / f.name)
            logger.info("AIRI data downloaded to %s", target)
        else:
            logger.warning("No 'data' directory found in cloned AIRI repo")
    finally:
        if tmp_dir.exists():
            import shutil

            shutil.rmtree(tmp_dir, ignore_errors=True)

    return target
