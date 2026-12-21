"""Rebuild JSON and CSV reports."""

import csv
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def write_json(path: Path, data: Any) -> None:
    """Write a single object to a pretty-printed JSON file.

    Used for metrics summaries, reports, and manifests. It
    creates the parent directory, uses ``default=str`` so dataclass/Pydantic
    values that aren't natively serialisable (paths, datetimes) still write, and
    sets ``ensure_ascii=False`` so Chinese prompts and responses stay readable
    rather than becoming ``\\uXXXX`` escapes.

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
    """Write a list of dicts to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        if not append:
            path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(records[0].keys())

    file_exists = path.exists() and path.stat().st_size > 0
    mode = "a" if (append and file_exists) else "w"
    write_header = mode == "w" or not file_exists

    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(records)
    logger.debug("Wrote %d rows to %s (append=%s)", len(records), path, append)
