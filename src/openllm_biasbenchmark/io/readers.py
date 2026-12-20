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

from openllm_biasbenchmark.config import JUDGE_DIR, METRICS_DIR, RUNS_DIR, model_subdir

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


DedupKey = tuple[Any, Any, Any, Any, Any]


def dedup_key(
    model_id: Any,
    sample_id: Any,
    prompt_template_id: Any,
    language: Any,
    seed: Any,
) -> DedupKey:
    """Build the key that identifies one generation for resumability.

    Every pipeline's generation loop and every reader that deduplicates run
    records has to agree on this tuple's *order*, or a resumed run silently skips
    the wrong rows. Funnelling all of them through one function means the order
    is stated once.
    """
    return (model_id, sample_id, prompt_template_id, language, seed)


def load_existing_dedup_keys(path: Path) -> set[DedupKey]:
    """Load deduplication keys from an existing results JSONL file.

    Each key is ``(model_id, sample_id, prompt_template_id, language, seed)``.
    This enables resumable runs — any result already present is skipped.
    """
    keys: set[DedupKey] = set()
    if not path.exists():
        return keys
    records = read_jsonl(path)
    for r in records:
        if isinstance(r, dict):
            try:
                # Strict lookups with an int() coercion: a record missing a key
                # field, or carrying a non-numeric seed, can't be matched against
                # a generation loop's key, so skipping it is the safe reading.
                key = dedup_key(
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


def _read_deduped(
    directory: Path, prefix: str, safe_model: str, key: Callable[[dict], Any]
) -> list[dict]:
    """Read every ``<prefix>_<safe_model>_*.jsonl`` under *directory*, first seen wins.

    The traversal every "read back everything this model ever produced" caller
    needs: filenames carry a fresh ``utc_timestamp()``, so a model's output for one
    benchmark is spread over however many files it took to finish, and a resumed
    run's files overlap. Sorting by name puts them in run order, so the record kept
    for a duplicated ``key`` is the earliest.

    Non-dict lines are skipped rather than keyed — ``read_jsonl`` has already
    logged them, and no key function can be expected to survive them.
    """
    seen: set = set()
    records: list[dict] = []
    for path in sorted(directory.glob(f"{prefix}_{safe_model}_*.jsonl")):
        for rec in read_jsonl(path):
            if not isinstance(rec, dict):
                continue
            k = key(rec)
            if k in seen:
                continue
            seen.add(k)
            records.append(rec)
    return records


def _run_record_key(rec: dict) -> DedupKey:
    """Dedup key for a generation record read back for *scoring*.

    Tolerant ``.get()`` lookups, unlike :func:`load_existing_dedup_keys`: that one
    matches against a generation loop's keys, so an unmatchable record is better
    dropped, whereas here a record with a missing field should still be scored
    once rather than disappear.
    """
    return dedup_key(
        rec.get("model_id"),
        rec.get("sample_id"),
        rec.get("prompt_template_id"),
        rec.get("language"),
        rec.get("seed"),
    )


def read_all_run_records(prefix: str, safe_model: str, *, variant: str | None = None) -> list[dict]:
    """Concatenate generation rows across all ``<prefix>_<safe_model>_*.jsonl`` run files.

    Reads every timestamped run file for a model and deduplicates on
    ``(model_id, sample_id, prompt_template_id, language, seed)`` so overlapping
    files don't double-count. ``variant`` scopes the read to a run-config
    sub-directory (e.g. ``nothink``). Used by pipelines whose run filenames are
    timestamped, so a resumed run still scores the full dataset.
    """
    return _read_deduped(
        model_subdir(RUNS_DIR, safe_model, variant=variant, create=False),
        prefix,
        safe_model,
        _run_record_key,
    )


def read_all_judge_records(
    prefix: str,
    safe_model: str,
    *,
    key: Callable[[dict], Any],
    variant: str | None = None,
    directory: Path | None = None,
) -> list[dict]:
    """Concatenate judge rows across all ``<prefix>_<safe_model>_*.jsonl`` judge files.

    Deduplicates with ``key(rec)`` (e.g. ``sample_id``, or ``(sample_id,
    language)`` for bilingual datasets) so resumed runs report complete labels.
    ``variant`` scopes the read to a run-config sub-directory.

    ``directory`` reads a specific directory instead of deriving one from
    ``JUDGE_DIR`` — used by the re-judge pipeline, whose files live in a
    judge-scoped ``rejudge_<judge>/`` sub-directory so two judges' results stay
    separable. It supersedes ``variant``, which is already baked into the path
    the caller built. Globbing a directory that does not exist yields nothing.
    """
    judge_dir = (
        directory
        if directory is not None
        else model_subdir(JUDGE_DIR, safe_model, variant=variant, create=False)
    )
    return _read_deduped(judge_dir, prefix, safe_model, key)


def latest_metrics_json(prefix: str, safe_model: str, *, variant: str | None = None) -> dict | None:
    """Load the most recent ``<prefix>_<safe_model>_*.json`` metrics file for a model.

    Metrics filenames end in a sortable ``utc_timestamp()``, so the lexicographic
    maximum is the newest run. Returns ``None`` when no file matches or the newest
    one can't be parsed — every caller treats a missing file as "not run yet".
    ``variant`` scopes the lookup to a run-config sub-directory (e.g. ``nothink``).
    """
    metrics_dir = model_subdir(METRICS_DIR, safe_model, variant=variant, create=False)
    files = sorted(metrics_dir.glob(f"{prefix}_{safe_model}_*.json"), reverse=True)
    if not files:
        return None
    try:
        with open(files[0], encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to load %s: %s", files[0], exc)
        return None
