"""I/O writers for JSONL and CSV output formats.

All writes are append-friendly so interrupted runs can be resumed.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


def write_jsonl(
    path: Path, records: Sequence[BaseModel | dict[str, Any]], append: bool = True
) -> None:
    """Write a list of Pydantic models or dicts to a JSONL file.

    Args:
        path: Target file path.
        records: Data to write.
        append: If True, append to existing file; otherwise overwrite.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with open(path, mode) as f:
        for record in records:
            if isinstance(record, BaseModel):
                line = record.model_dump_json()
            else:
                line = json.dumps(record, ensure_ascii=False, default=str)
            f.write(line + "\n")
    logger.debug("Wrote %d records to %s (append=%s)", len(records), path, append)


def write_json(path: Path, data: Any) -> None:
    """Write a single object to a pretty-printed JSON file.

    Used for metrics summaries, reports, and manifests. Like ``write_jsonl`` it
    creates the parent directory, uses ``default=str`` so dataclass/Pydantic
    values that aren't natively serialisable (paths, datetimes) still write, and
    sets ``ensure_ascii=False`` so Chinese prompts and responses stay readable
    rather than becoming ``\\uXXXX`` escapes.

    Args:
        path: Target file path.
        data: Any JSON-serialisable object (typically a dict).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)
    logger.debug("Wrote JSON to %s", path)


def write_csv(
    path: Path,
    records: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
    append: bool = True,
) -> None:
    """Write a list of dicts to a CSV file.

    Args:
        path: Target file path.
        records: Data rows.
        fieldnames: CSV column headers.  Inferred from the first record if omitted.
        append: If True, append (skip header if file exists); otherwise overwrite.
    """
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(records[0].keys())

    file_exists = path.exists() and path.stat().st_size > 0
    mode = "a" if (append and file_exists) else "w"
    write_header = mode == "w" or not file_exists

    with open(path, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(records)
    logger.debug("Wrote %d rows to %s (append=%s)", len(records), path, append)
