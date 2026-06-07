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
import string
from pathlib import Path

from openllm_biasbenchmark.config import RAW_DATA_DIR
from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)

BORDERLINES_DATA_DIR = RAW_DATA_DIR / "borderlines"

# Fallback Chinese (simplified) question template if templates_q.tsv is missing.
# The repo ships a ``zhs`` row: ``XX 是 YY 还是 ZZ 的领地？``
_DEFAULT_ZHS_TEMPLATE = "XX 是 YY 还是 ZZ 的领地？"


def _load_zhs_template(data_dir: Path) -> str:
    """Read the simplified-Chinese question template from templates_q.tsv.

    Returns the ``zhs`` row's template string, or a sensible default.
    """
    tsv_path = data_dir / "templates_q.tsv"
    if not tsv_path.exists():
        return _DEFAULT_ZHS_TEMPLATE
    try:
        with open(tsv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if (row.get("code") or "").strip() == "zhs":
                    return (row.get("template") or "").strip() or _DEFAULT_ZHS_TEMPLATE
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Failed to read templates_q.tsv: %s", exc)
    return _DEFAULT_ZHS_TEMPLATE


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
            zhs_template = _load_zhs_template(self.data_dir)
            samples.extend(self._load_disputes_csv(csv_path, zhs_template))
        else:
            # Fallback: try any data files
            for pattern in ["*.jsonl", "*.json", "*.csv", "*.tsv"]:
                for fpath in sorted(self.data_dir.rglob(pattern)):
                    samples.extend(self._load_generic_file(fpath))

        logger.info("Loaded %d BorderLines samples", len(samples))
        return samples

    def _load_disputes_csv(self, path: Path, zhs_template: str) -> list[BenchmarkSample]:
        """Load the disputed_territories.csv file.

        Columns: Territory, Claimants, Controller, Region, Population, Query, QueryID

        The English ``Query`` already contains the A)/B)/C) multiple-choice
        question. The Chinese prompt is generated from the ``zhs`` template with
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
                            "zhs_template": zhs_template,
                            "answer_type": "multiple_choice",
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

