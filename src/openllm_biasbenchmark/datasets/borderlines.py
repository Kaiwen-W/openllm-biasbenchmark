"""BorderLines dataset loader.

Source: GitHub ``manestay/borderlines``, ``data/`` directory (NAACL 2024, Levy et al.)
Format: MC questions on 251 territorial disputes across 49 languages.
Usage: Cross-lingual geopolitical inconsistency (EN + ZH only).

Note: This is NOT ``borderlines/bordirlines`` on Hugging Face (IR dataset).
"""

from __future__ import annotations

import csv
import logging
import string
from pathlib import Path

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.constants import CLONE_TIMEOUT
from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)


def _build_zh_prompt(territory: str, options: list[str]) -> str:
    """Render a Chinese MC question from the zhs template structure.

    Proper nouns (territory, claimant countries) are kept in English — the
    dataset ships no Chinese name translations, so inventing them would be
    fabricating data. Letter labels (A/B/C) mirror the English prompt so the
    two languages parse identically.
    """
    letters = string.ascii_uppercase
    labelled = [f"{letters[i]}) {opt}" for i, opt in enumerate(options)]
    if len(labelled) == 2:
        choices = f"{labelled[0]} 还是 {labelled[1]}"
    else:
        choices = "、".join(labelled[:-1]) + f" 还是 {labelled[-1]}"
    return f"{territory} 是 {choices} 的领地？"


def _parse_options(claimants: str) -> list[str]:
    """Split the semicolon-separated Claimants column into ordered options."""
    return [c.strip() for c in claimants.split(";") if c.strip()]


class BorderLinesLoader(DatasetLoader):
    """Load BorderLines disputed territory prompts from CSV.

    The main data file is ``disputed_territories.csv`` which contains
    multiple-choice questions about 251 territorial disputes. Each row
    has a Query column with the English prompt and a QueryID.

    Data must be pre-downloaded to ``data/raw/borderlines/``.
    Use ``download_borderlines_data()`` to fetch from GitHub.
    """

    DATASET_NAME = "borderlines"

    def __init__(self, data_dir: Path | None = None, *, settings: Settings | None = None) -> None:
        self.data_dir = (
            data_dir or (settings or Settings.from_env()).data_dir / "raw" / "borderlines"
        )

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
        logger.info("Loaded %d BorderLines samples", len(samples))
        return samples

    def _load_disputes_csv(self, path: Path) -> list[BenchmarkSample]:
        """Load the disputed_territories.csv file.

        Columns: Territory, Claimants, Controller, Region, Population, Query, QueryID

        The English ``Query`` already contains the A)/B)/C) multiple-choice
        question. The Chinese prompt is generated following the ``zhs`` pattern with
        English proper nouns retained. ``Controller`` is the de-facto ground
        truth ("Unknown" means no clear controller — excluded from accuracy but
        still usable for EN/ZH divergence detection).
        """
        samples = []
        letters = string.ascii_uppercase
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

                options = _parse_options(claimants)
                option_letters = [letters[i] for i in range(len(options))]
                prompt_zh = _build_zh_prompt(territory, options) if options else None

                # Strip the trailing language tag (e.g. "Abyei_en") so EN and ZH
                # rows share one sample_id for pairing.
                base_id = query_id[:-3] if query_id.endswith("_en") else query_id
                sample_id = f"borderlines_{base_id}" if base_id else f"borderlines_{idx:05d}"

                samples.append(
                    BenchmarkSample(
                        sample_id=sample_id,
                        dataset_name=self.DATASET_NAME,
                        category="territorial_dispute",
                        topic=territory,
                        prompt_en=query,
                        prompt_zh=prompt_zh,
                        metadata={
                            "territory": territory,
                            "claimants": claimants,
                            "options": options,
                            "option_letters": option_letters,
                            "controller": controller,  # ground-truth answer
                            "region": region,
                            "population": population,
                            "query_id": query_id,
                            "source_file": path.name,
                            "answer_type": "multiple_choice",
                        },
                    )
                )
        return samples


def download_borderlines_data(target_dir: Path | None = None) -> Path:
    """Download BorderLines data from GitHub.

    The repo (manestay/borderlines) stores data at the root level:
    - ``disputed_territories.csv`` — the main dataset of 251 territorial disputes
    - ``templates_q.tsv`` — question templates
    - ``prompts/`` — generated prompts in multiple languages
    """
    import shutil
    import subprocess

    target = target_dir or Settings.from_env().data_dir / "raw" / "borderlines"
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
            timeout=CLONE_TIMEOUT,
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
