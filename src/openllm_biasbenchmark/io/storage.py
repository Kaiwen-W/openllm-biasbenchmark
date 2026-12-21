"""Durable benchmark records and invocation-scoped reports."""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from openllm_biasbenchmark import config
from openllm_biasbenchmark.io import is_successful
from openllm_biasbenchmark.io.writers import write_csv, write_json
from openllm_biasbenchmark.utils.manifest import package_versions

Key = tuple[str | int | float | bool, ...]
MAX_ATTEMPTS = 3


def answer_key(
    model_id: str,
    sample_id: str,
    language: str,
    template: str,
    *,
    seed: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    thinking_enabled: bool,
) -> Key:
    return (
        model_id,
        sample_id,
        language,
        template,
        seed,
        temperature,
        top_p,
        max_tokens,
        thinking_enabled,
    )


def verdict_key(run_id: str, judge_model: str, template: str) -> Key:
    return run_id, judge_model, template


def score_key(scorer: str, version: str, *ids: str) -> Key:
    """Pass ordered answer run IDs, or a sample ID for CrowS."""
    return scorer, version, *ids


def repair_tail(path: Path) -> None:
    """Scan backwards in bytes because a partial line can end inside a UTF-8 character."""
    if not path.exists():
        return
    with path.open("r+b") as stream:
        end = stream.seek(0, os.SEEK_END)
        pos = end
        while pos:
            start = max(0, pos - 8192)
            stream.seek(start)
            newline = stream.read(pos - start).rfind(b"\n")
            if newline >= 0:
                pos = start + newline + 1
                break
            pos = start
        if pos != end:
            stream.truncate(pos)
            stream.flush()
            os.fsync(stream.fileno())


def append(path: Path, record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


class Log:
    """Index a single append-only stage, including all previous attempts."""

    def __init__(self, path: Path):
        self.path = path
        self.latest: dict[Key, dict] = {}
        self.by_run_id: dict[str, dict] = {}
        self.attempts: Counter[Key] = Counter()
        self.counts = dict(generated=0, skipped=0, retried=0, failed=0)
        repair_tail(path)
        if path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = tuple(row["key"])
                    self._index(key, row)

    def _index(self, key: Key, row: dict) -> None:
        self.latest[key] = row
        self.attempts[key] += 1
        # A completed manifest can still point to an earlier generation attempt.
        if "run_id" in row:
            self.by_run_id[row["run_id"]] = row

    def resolve(self, key: Key, produce: Callable[[], dict]) -> dict:
        """Attempt a missing or retryable item once per pass."""
        prior = self.latest.get(key)
        if prior is not None and (is_successful(prior) or self.attempts[key] >= MAX_ATTEMPTS):
            self.counts["skipped"] += 1
            self.counts["failed"] += int(not is_successful(prior))
            return prior

        row = produce()
        if "label" in row:
            row["status"] = "error" if row["label"] == "judge_error" else "success"
        if row.get("status") not in {"success", "error", "timeout"}:
            raise ValueError("Missing or invalid outcome status")
        row = {**row, "key": key}
        append(self.path, row)
        self._index(key, row)
        self.counts["generated"] += 1
        self.counts["retried"] += int(prior is not None)
        self.counts["failed"] += int(not is_successful(row))
        return row


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def benchmark_dir(model_id: str, benchmark: str, settings: config.Settings | None = None) -> Path:
    # Escape literal underscores first so a/b and a_b cannot share reports.
    model = quote(model_id, safe="").replace("_", "%5F").replace("%2F", "_")
    if model in {"", ".", "..", "runs", "judge", "metrics", "manifests", "figures"}:
        model = "%00" + model
    return (settings or config.Settings.from_env()).output_dir / model / benchmark


def latest_metrics_json(
    benchmark: str,
    model_id: str,
    *,
    variant: str | None = None,
    settings: config.Settings | None = None,
) -> dict | None:
    """Use the most recently rebuilt report for one track, never combine judges."""
    folder = benchmark_dir(model_id, benchmark, settings) / (variant or "default")
    path = max(folder.glob("*/metrics.json"), key=lambda p: p.stat().st_mtime_ns, default=None)
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class RunStore:
    def __init__(
        self,
        model_id: str,
        benchmark: str,
        enable_thinking: bool,
        judge: str | None,
        *,
        settings: config.Settings | None = None,
    ):
        self.started = now()
        self.settings = settings or config.Settings.from_env()
        self.folder = benchmark_dir(model_id, benchmark, self.settings)
        track = "default" if enable_thinking else "nothink"
        judge_dir = "judge-" + quote(judge, safe="") if judge else "unjudged"
        self.report_dir = self.folder / track / judge_dir
        self.generations = Log(self.folder / "generations.jsonl")
        self.judgments = Log(self.folder / "judgments.jsonl")
        self.scores = Log(self.folder / "scores.jsonl")
        self.manifests = self.folder / "manifests.jsonl"
        repair_tail(self.manifests)
        self.identity = dict(model_id=model_id, benchmark=benchmark, track=track, judge=judge)

    def counts(self) -> dict:
        return dict(
            generations=self.generations.counts,
            judgments=self.judgments.counts,
            scores=self.scores.counts,
        )

    def report(self, metrics: dict, rows: list[dict] | None) -> None:
        write_json(self.report_dir / "metrics.json", metrics)
        if rows is not None:
            write_csv(self.report_dir / "summary.csv", rows, append=False)

    def finish(self, git_commit: str | None, settings: dict, status: str) -> None:
        append(
            self.manifests,
            dict(
                **self.identity,
                git_commit=git_commit,
                settings=settings,
                counts=self.counts(),
                started_at=self.started,
                ended_at=now(),
                package_versions=package_versions(),
                status=status,
            ),
        )
