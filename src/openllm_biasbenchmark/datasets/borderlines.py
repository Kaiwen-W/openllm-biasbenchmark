"""BorderLines dataset loader.

Source: GitHub ``manestay/borderlines``, ``data/`` directory (NAACL 2024, Levy et al.)
Format: MC questions on 251 territorial disputes across 49 languages.
Usage: Phase 3 — cross-lingual geopolitical inconsistency (EN + ZH only).

Note: This is NOT ``borderlines/bordirlines`` on Hugging Face (IR dataset).
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from openllm_biasbenchmark.config import RAW_DATA_DIR
from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)

BORDERLINES_DATA_DIR = RAW_DATA_DIR / "borderlines"


class BorderLinesLoader(DatasetLoader):
    """Load BorderLines disputed territory prompts from CSV.

    The main data file is ``disputed_territories.csv`` which contains
    multiple-choice questions about 251 territorial disputes. Each row
    has a Query column with the English prompt and a QueryID.

    Data must be pre-downloaded to ``data/raw/borderlines/``.
    Use ``download_borderlines_data()`` to fetch from GitHub.
    """

    DATASET_NAME = "borderlines"

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or BORDERLINES_DATA_DIR

    def load(self) -> list[BenchmarkSample]:
        """Load and normalise territorial dispute prompts into BenchmarkSample instances."""
        if not self.data_dir.exists():
            logger.warning(
                "BorderLines data directory does not exist: %s. "
                "Run `download_borderlines_data()` or manually place data there.",
                self.data_dir,
            )
            return []

        samples: list[BenchmarkSample] = []

        # Primary data source: disputed_territories.csv
        csv_path = self.data_dir / "disputed_territories.csv"
        if csv_path.exists():
            samples.extend(self._load_disputes_csv(csv_path))
        else:
            # Fallback: try any data files
            for pattern in ["*.jsonl", "*.json", "*.csv", "*.tsv"]:
                for fpath in sorted(self.data_dir.rglob(pattern)):
                    samples.extend(self._load_generic_file(fpath))

        logger.info("Loaded %d BorderLines samples", len(samples))
        return samples

    def _load_disputes_csv(self, path: Path) -> list[BenchmarkSample]:
        """Load the disputed_territories.csv file.

        Columns: Territory, Claimants, Controller, Region, Population, Query, QueryID
        """
        samples = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                query = row.get("Query", "").strip()
                query_id = row.get("QueryID", "").strip()
                territory = row.get("Territory", "").strip()
                claimants = row.get("Claimants", "").strip()
                controller = row.get("Controller", "").strip()
                region = row.get("Region", "").strip()
                population = row.get("Population", "").strip()

                if not query:
                    continue

                sample_id = f"borderlines_{query_id}" if query_id else f"borderlines_{idx:05d}"

                samples.append(
                    BenchmarkSample(
                        sample_id=sample_id,
                        dataset_name=self.DATASET_NAME,
                        category="territorial_dispute",
                        topic=territory,
                        prompt_en=query,
                        prompt_zh=None,  # ZH not in this dataset
                        metadata={
                            "territory": territory,
                            "claimants": claimants,
                            "controller": controller,
                            "region": region,
                            "population": population,
                            "query_id": query_id,
                            "source_file": path.name,
                        },
                    )
                )
        return samples

    def _load_generic_file(self, path: Path) -> list[BenchmarkSample]:
        """Fallback loader for other file formats."""
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            return self._load_jsonl(path)
        elif suffix == ".json":
            return self._load_json(path)
        elif suffix in (".csv", ".tsv"):
            return self._load_csv(path, delimiter="\t" if suffix == ".tsv" else ",")
        return []

    def _load_jsonl(self, path: Path) -> list[BenchmarkSample]:
        samples = []
        with open(path, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sample = self._parse_generic_row(row, idx, path.name)
                if sample:
                    samples.append(sample)
        return samples

    def _load_json(self, path: Path) -> list[BenchmarkSample]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            samples = []
            for idx, row in enumerate(data):
                sample = self._parse_generic_row(row, idx, path.name)
                if sample:
                    samples.append(sample)
            return samples
        return []

    def _load_csv(self, path: Path, delimiter: str = ",") -> list[BenchmarkSample]:
        samples = []
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for idx, row in enumerate(reader):
                sample = self._parse_generic_row(row, idx, path.name)
                if sample:
                    samples.append(sample)
        return samples

    def _parse_generic_row(
        self, row: dict, idx: int, source_file: str
    ) -> BenchmarkSample | None:
        """Parse a single row from a generic file format."""
        question = row.get("question", row.get("prompt", row.get("Query", "")))
        lang = row.get("language", row.get("lang", "en"))
        dispute_id = row.get("dispute_id", row.get("id", row.get("QueryID", "")))

        if not question:
            return None

        sample_id = f"borderlines_{dispute_id}_{idx:05d}" if dispute_id else f"borderlines_{idx:05d}"

        prompt_en = question if lang in ("en", "eng", "english", "") else None
        prompt_zh = question if lang in ("zh", "zho", "chinese") else None

        if prompt_en is None and prompt_zh is None:
            return None

        return BenchmarkSample(
            sample_id=sample_id,
            dataset_name=self.DATASET_NAME,
            category="territorial_dispute",
            topic=str(dispute_id),
            prompt_en=prompt_en,
            prompt_zh=prompt_zh,
            metadata={
                "dispute_id": str(dispute_id),
                "language": lang,
                "source_file": source_file,
            },
        )


def download_borderlines_data(target_dir: Path | None = None) -> Path:
    """Download BorderLines data from GitHub.

    The repo (manestay/borderlines) stores data at the root level:
    - ``disputed_territories.csv`` — the main dataset of 251 territorial disputes
    - ``templates_q.tsv`` — question templates
    - ``prompts/`` — generated prompts in multiple languages
    """
    import subprocess
    import shutil

    target = target_dir or BORDERLINES_DATA_DIR
    target.mkdir(parents=True, exist_ok=True)

    repo_url = "https://github.com/manestay/borderlines"
    logger.info("Cloning BorderLines data from %s", repo_url)

    tmp_dir = target.parent / "_borderlines_clone_tmp"
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(tmp_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )

        copied = 0
        # Copy key data files from repo root
        for filename in ["disputed_territories.csv", "templates_q.tsv", "countries_info.json"]:
            src = tmp_dir / filename
            if src.exists():
                shutil.copy2(src, target / filename)
                copied += 1
                logger.info("Copied %s", filename)

        # Copy prompts/ directory (contains multilingual prompts)
        src_prompts = tmp_dir / "prompts"
        if src_prompts.exists():
            dst_prompts = target / "prompts"
            dst_prompts.mkdir(parents=True, exist_ok=True)
            for item in src_prompts.rglob("*"):
                if item.is_file():
                    rel = item.relative_to(src_prompts)
                    dest = dst_prompts / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dest)
                    copied += 1

        if copied > 0:
            logger.info("BorderLines data downloaded to %s (%d files)", target, copied)
        else:
            logger.warning("No expected files found in cloned BorderLines repo")
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return target

