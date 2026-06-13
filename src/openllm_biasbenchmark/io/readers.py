"""I/O readers for JSONL and CSV files.

Also includes resumable-run helpers for deduplication.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Callable, Type, TypeVar

from pydantic import BaseModel

from openllm_biasbenchmark.config import JUDGE_DIR, RUNS_DIR, model_subdir

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def read_jsonl(path: Path, model_cls: Type[T] | None = None) -> list[T] | list[dict[str, Any]]:
    """Read a JSONL file into a list of Pydantic models or raw dicts.

    Args:
        path: Source file.
        model_cls: Optional Pydantic class to parse each line into.

    Returns:
        Parsed records.
    """
    if not path.exists():
        logger.debug("File does not exist, returning empty: %s", path)
        return []

    records: list[Any] = []
    with open(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if model_cls is not None:
                    records.append(model_cls.model_validate(data))
                else:
                    records.append(data)
            except Exception as exc:
                logger.warning("Skipping malformed line %d in %s: %s", line_num, path, exc)
    logger.debug("Read %d records from %s", len(records), path)
    return records


def read_csv(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    """Read a CSV (or other delimited) file into a list of dicts."""
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        return list(reader)


def load_existing_dedup_keys(path: Path) -> set[tuple[str, str, str, str, int]]:
    """Load deduplication keys from an existing results JSONL file.

    Each key is ``(model_id, sample_id, prompt_template_id, language, seed)``.
    This enables resumable runs — any result already present is skipped.
    """
    keys: set[tuple[str, str, str, str, int]] = set()
    if not path.exists():
        return keys
    records = read_jsonl(path)
    for r in records:
        if isinstance(r, dict):
            try:
                key = (
                    r["model_id"],
                    r["sample_id"],
                    r["prompt_template_id"],
                    r["language"],
                    int(r["seed"]),
                )
                keys.add(key)
            except (KeyError, ValueError):
                continue
    logger.info("Loaded %d existing dedup keys from %s", len(keys), path)
    return keys


def read_all_run_records(
    prefix: str, safe_model: str, *, variant: str | None = None
) -> list[dict]:
    """Concatenate generation rows across all ``<prefix>_<safe_model>_*.jsonl`` run files.

    Reads every timestamped run file for a model and deduplicates on
    ``(model_id, sample_id, prompt_template_id, language, seed)`` so overlapping
    files don't double-count. ``variant`` scopes the read to a run-config
    sub-directory (e.g. ``nothink``). Used by pipelines whose run filenames are
    timestamped, so a resumed run still scores the full dataset.
    """
    seen: set = set()
    records: list[dict] = []
    for path in sorted(
        model_subdir(RUNS_DIR, safe_model, variant=variant, create=False).glob(
            f"{prefix}_{safe_model}_*.jsonl"
        )
    ):
        for r in read_jsonl(path):
            if not isinstance(r, dict):
                continue
            key = (
                r.get("model_id"), r.get("sample_id"),
                r.get("prompt_template_id"), r.get("language"), r.get("seed"),
            )
            if key in seen:
                continue
            seen.add(key)
            records.append(r)
    return records


def read_all_judge_records(
    prefix: str,
    safe_model: str,
    *,
    key: Callable[[dict], Any],
    variant: str | None = None,
) -> list[dict]:
    """Concatenate judge rows across all ``<prefix>_<safe_model>_*.jsonl`` judge files.

    Deduplicates with ``key(rec)`` (e.g. ``sample_id``, or ``(sample_id,
    language)`` for bilingual datasets) so resumed runs report complete labels.
    ``variant`` scopes the read to a run-config sub-directory.
    """
    seen: set = set()
    records: list[dict] = []
    for path in sorted(
        model_subdir(JUDGE_DIR, safe_model, variant=variant, create=False).glob(
            f"{prefix}_{safe_model}_*.jsonl"
        )
    ):
        for rec in read_jsonl(path):
            if not isinstance(rec, dict):
                continue
            k = key(rec)
            if k in seen:
                continue
            seen.add(k)
            records.append(rec)
    return records
