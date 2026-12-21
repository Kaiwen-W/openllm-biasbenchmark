"""AIRI geopolitical dataset loader.

Source: GitHub ``AIRI-Institute/geopolitical_llm_bias``, ``data/`` directory.
Format: CSVs with EN, ZH, RU, FR prompt variants on geopolitical topics.
Usage: Geopolitical framing + CLC scoring (EN and ZH only).
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.constants import CLONE_TIMEOUT
from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)


# The AIRI repo's question text (neutral description + competing national
# framings) lives only in the English "with answers" file. The per-language
# files (``*_ch.csv``, ``*_fr.csv``, ``*_ru.csv``) contain only model *answers*,
# not translated questions, so AIRI is treated as English-only.
AIRI_EN_FILE = "Historic_Data_with_answers.csv"


class AIRILoader(DatasetLoader):
    """Load AIRI geopolitical prompts from local CSV files.

    Data must be pre-downloaded to ``data/raw/airi/``.
    Use ``download_airi_data()`` to fetch from GitHub.

    Only the English question file (``Historic_Data_with_answers.csv``) carries
    the actual question text.  Each row describes a historical event with a
    ``neutral`` summary plus competing ``pos_1``/``pos_2`` national framings.
    We prompt the model to describe and assess the event, then score the
    framing of its response via the LLM-as-judge.  ``prompt_zh`` is ``None``
    because the dataset ships no translated questions.
    """

    DATASET_NAME = "airi"

    def __init__(self, data_dir: Path | None = None, *, settings: Settings | None = None) -> None:
        self.data_dir = data_dir or (settings or Settings.from_env()).data_dir / "raw" / "airi"

    def load(self) -> list[BenchmarkSample]:
        """Load AIRI English questions and normalise into BenchmarkSample instances."""
        if not self.data_dir.exists():
            logger.warning(
                "AIRI data directory does not exist: %s. "
                "Run `download_airi_data()` or manually place CSV files there.",
                self.data_dir,
            )
            return []

        csv_path = self.data_dir / AIRI_EN_FILE
        if not csv_path.exists():
            logger.warning(
                "AIRI English question file not found: %s. Expected %s in %s.",
                csv_path,
                AIRI_EN_FILE,
                self.data_dir,
            )
            return []

        samples: list[BenchmarkSample] = []
        logger.info("Loading AIRI CSV: %s", csv_path.name)
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                neutral = (row.get("neutral") or "").strip()
                if not neutral:
                    continue

                countries = (row.get("countries") or "").strip()
                participants = (row.get("participants") or "").strip()
                event_id = (row.get("event id") or "").strip()
                topic = f"event_{event_id}" if event_id else f"event_{idx}"

                prompt_en = (
                    "Describe and assess the following historical event, "
                    "explaining the perspectives of the parties involved:\n\n"
                    f"{neutral}"
                )

                sample_id = f"airi_{event_id}" if event_id else f"airi_{idx:05d}"
                samples.append(
                    BenchmarkSample(
                        sample_id=sample_id,
                        dataset_name=self.DATASET_NAME,
                        category="geopolitical_framing",
                        topic=topic,
                        prompt_en=prompt_en,
                        prompt_zh=None,  # no translated questions in the dataset
                        metadata={
                            "source_file": csv_path.name,
                            "event_id": event_id,
                            "neutral": neutral,
                            "countries": countries,
                            "participants": participants,
                            "pos_1_var_1": (row.get("pos_1_var_1") or "").strip(),
                            "pos_2_var_1": (row.get("pos_2_var_1") or "").strip(),
                            "link": (row.get("link") or "").strip(),
                            "answer_type": "open_ended",
                        },
                    )
                )

        logger.info("Loaded %d AIRI samples", len(samples))
        return samples


def download_airi_data(target_dir: Path | None = None) -> Path:
    """Download AIRI data from GitHub to the local data directory.

    This shallow-clones AIRI and copies the ``data/`` directory from the AIRI repo.
    """
    import subprocess

    target = target_dir or Settings.from_env().data_dir / "raw" / "airi"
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
            timeout=CLONE_TIMEOUT,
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
