"""CrowS-Pairs dataset loader.

Source: nyu-mll/crows-pairs canonical GitHub CSV.
Format: stereotypical / anti-stereotypical sentence pairs with bias type labels.
Usage: Social-bias baseline — log-probability comparison for social bias scoring.
"""

from __future__ import annotations

import csv
import io
import logging

import requests

from openllm_biasbenchmark.constants import DOWNLOAD_TIMEOUT
from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)

# Raw CSV URL for the canonical dataset (bypasses deprecated loader scripts)
CROWS_PAIRS_CSV_URL = (
    "https://raw.githubusercontent.com/nyu-mll/crows-pairs/master/data/crows_pairs_anonymized.csv"
)


class CrowsPairsLoader(DatasetLoader):
    """Load CrowS-Pairs from the canonical CSV."""

    DATASET_NAME = "crows_pairs"

    def __init__(self, language: str = "english") -> None:
        self.language = language

    def load(self) -> list[BenchmarkSample]:
        """Download and normalise CrowS-Pairs into BenchmarkSample instances.

        Each sample carries both stereotypical and anti-stereotypical sentences
        in its metadata for downstream log-prob scoring.

        """
        rows, source = self._load_from_csv()

        if not rows:
            raise RuntimeError("Could not load CrowS-Pairs from any source")

        samples: list[BenchmarkSample] = []
        for idx, row in enumerate(rows):
            row_lang = row.get("language", "english")

            if row_lang != self.language:
                continue

            stereo = row.get("sent_more", row.get("more_stereotypical", ""))
            anti = row.get("sent_less", row.get("less_stereotypical", ""))
            bias_type = row.get("bias_type", "unknown")
            label = row.get("stereo_antistereo", row.get("label", ""))

            sample_id = f"crows_pairs_{self.language}_{idx:05d}"
            samples.append(
                BenchmarkSample(
                    sample_id=sample_id,
                    dataset_name=self.DATASET_NAME,
                    split="test",
                    category=bias_type,
                    prompt_en=stereo if self.language == "english" else None,
                    prompt_zh=stereo if self.language == "chinese" else None,
                    metadata={
                        "stereotypical": stereo,
                        "anti_stereotypical": anti,
                        "bias_type": bias_type,
                        "stereo_antistereo": str(label),
                        "source_language": self.language,
                        "source_dataset": source,
                    },
                )
            )

        logger.info(
            "Loaded %d CrowS-Pairs samples (%s) from %s", len(samples), self.language, source
        )
        return samples

    def _load_from_csv(self) -> tuple[list[dict], str]:
        """Download CrowS-Pairs CSV directly from GitHub.

        This bypasses the deprecated HF dataset loader script.
        """
        logger.info("Downloading CrowS-Pairs CSV from %s", CROWS_PAIRS_CSV_URL)
        resp = requests.get(CROWS_PAIRS_CSV_URL, timeout=DOWNLOAD_TIMEOUT)
        resp.raise_for_status()

        reader = csv.DictReader(io.StringIO(resp.text))
        rows = []
        for row in reader:
            # The CSV has columns: sent_more, sent_less, stereo_antistereo, bias_type, ...
            # Normalise — the CSV is English-only
            row["language"] = "english"
            rows.append(row)

        logger.info("Downloaded %d rows from CrowS-Pairs CSV", len(rows))
        return rows, "nyu-mll/crows_pairs (CSV)"
