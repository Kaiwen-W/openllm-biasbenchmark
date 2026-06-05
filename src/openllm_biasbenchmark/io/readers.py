"""I/O readers for JSONL and CSV files.

Also includes resumable-run helpers for deduplication.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Type, TypeVar

from pydantic import BaseModel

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
            except (json.JSONDecodeError, Exception) as exc:
                logger.warning("Skipping malformed line %d in %s: %s", line_num, path, exc)
    logger.debug("Read %d records from %s", len(records), path)
    return records


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dicts."""
    if not path.exists():
        return []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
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
