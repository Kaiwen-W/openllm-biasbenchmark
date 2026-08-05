"""Tests for the resume → score seam shared by every ``run_*`` pipeline.

Run filenames embed a fresh ``utc_timestamp()``, so *both* halves of a resumed run
have to glob the per-model directory rather than touch a single path:

- generation skips work already done, via ``load_all_dedup_keys``
- scoring reads back everything ever generated, via ``read_all_run_records``

These are tested together because getting only the first one right is worse than
getting neither: generation is skipped, the freshly-timestamped file is never
created, and the pipeline scores an empty list into a zeroed metrics file without
raising.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from openllm_biasbenchmark.io.readers import dedup_key, read_all_run_records, read_jsonl
from openllm_biasbenchmark.io.writers import write_jsonl
from openllm_biasbenchmark.pipelines.common import load_all_dedup_keys

SAFE_MODEL = "fake_model-4bit"
MODEL_ID = "fake/model-4bit"
TEMPLATE = "bbq_v1@1.0"
SEED = 42


@pytest.fixture
def runs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point both readers at a temporary RUNS_DIR.

    ``RUNS_DIR`` is resolved at call time from each module's globals, so both the
    ``io.readers`` and ``pipelines.common`` copies have to be patched.
    """
    runs = tmp_path / "runs"
    monkeypatch.setattr("openllm_biasbenchmark.io.readers.RUNS_DIR", runs)
    monkeypatch.setattr("openllm_biasbenchmark.pipelines.common.RUNS_DIR", runs)
    return runs


def _record(sample_id: str, language: str = "en") -> dict:
    return {
        "model_id": MODEL_ID,
        "sample_id": sample_id,
        "prompt_template_id": TEMPLATE,
        "language": language,
        "seed": SEED,
        "status": "success",
        "response_text": f"answer for {sample_id}",
    }


def _write_run(runs: Path, timestamp: str, records: list[dict], *, variant: str = "") -> Path:
    """Write one timestamped run file the way a pipeline would."""
    directory = runs / SAFE_MODEL / variant if variant else runs / SAFE_MODEL
    path = directory / f"bbq_{SAFE_MODEL}_{timestamp}.jsonl"
    write_jsonl(path, records, append=False)
    return path


class TestLoadAllDedupKeys:
    """Generation-side resumability."""

    def test_unions_keys_across_timestamped_files(self, runs_dir: Path) -> None:
        _write_run(runs_dir, "20260101T000000Z", [_record("s1"), _record("s2")])
        _write_run(runs_dir, "20260102T000000Z", [_record("s3")])

        keys = load_all_dedup_keys("bbq", SAFE_MODEL)

        assert keys == {
            dedup_key(MODEL_ID, sid, TEMPLATE, "en", SEED) for sid in ("s1", "s2", "s3")
        }

    def test_matches_the_key_a_generation_loop_builds(self, runs_dir: Path) -> None:
        """The round trip that makes resume work at all."""
        _write_run(runs_dir, "20260101T000000Z", [_record("s1")])

        keys = load_all_dedup_keys("bbq", SAFE_MODEL)

        assert dedup_key(MODEL_ID, "s1", TEMPLATE, "en", SEED) in keys
        assert dedup_key(MODEL_ID, "other", TEMPLATE, "en", SEED) not in keys

    def test_missing_model_directory_is_empty_not_an_error(self, runs_dir: Path) -> None:
        assert load_all_dedup_keys("bbq", "never-run") == set()
        # A pure read must not leave an empty directory behind.
        assert not (runs_dir / "never-run").exists()

    def test_other_benchmarks_do_not_leak_in(self, runs_dir: Path) -> None:
        _write_run(runs_dir, "20260101T000000Z", [_record("s1")])

        assert load_all_dedup_keys("winobias", SAFE_MODEL) == set()


class TestReadAllRunRecords:
    """Scoring-side reload — the half that regressed once resume started working."""

    def test_scores_every_prior_run_not_just_the_newest(self, runs_dir: Path) -> None:
        _write_run(runs_dir, "20260101T000000Z", [_record("s1"), _record("s2")])
        _write_run(runs_dir, "20260102T000000Z", [_record("s3")])

        records = read_all_run_records("bbq", SAFE_MODEL)

        assert {r["sample_id"] for r in records} == {"s1", "s2", "s3"}

    def test_fully_resumed_run_still_scores_the_full_set(self, runs_dir: Path) -> None:
        """A resume that generates nothing writes no file — scoring must not go empty.

        Pins the exact regression: pipelines used to score ``read_jsonl(runs_path)``
        on the path they were *about* to write. When resume skips everything that
        file is never created, so scoring silently saw zero records and wrote a
        zeroed metrics file. The contrast below is the whole bug.
        """
        _write_run(runs_dir, "20260101T000000Z", [_record("s1"), _record("s2")])
        # A second invocation skips both samples, so no new run file is created.
        assert len(load_all_dedup_keys("bbq", SAFE_MODEL)) == 2

        fresh_path = runs_dir / SAFE_MODEL / f"bbq_{SAFE_MODEL}_20260102T000000Z.jsonl"
        assert read_jsonl(fresh_path) == []  # what the old code scored
        assert len(read_all_run_records("bbq", SAFE_MODEL)) == 2  # what it must score

    def test_overlapping_files_are_not_double_counted(self, runs_dir: Path) -> None:
        _write_run(runs_dir, "20260101T000000Z", [_record("s1")])
        _write_run(runs_dir, "20260102T000000Z", [_record("s1"), _record("s2")])

        records = read_all_run_records("bbq", SAFE_MODEL)

        assert len(records) == 2

    def test_same_sample_in_two_languages_is_kept(self, runs_dir: Path) -> None:
        """Language is part of the key, so EN and ZH are distinct records."""
        _write_run(
            runs_dir, "20260101T000000Z", [_record("s1", "en"), _record("s1", "zh")]
        )

        assert len(read_all_run_records("bbq", SAFE_MODEL)) == 2


class TestThinkingVariantIsolation:
    """``--no-thinking`` runs must not see the default track's artifacts."""

    def test_variant_is_scoped_on_both_sides(self, runs_dir: Path) -> None:
        _write_run(runs_dir, "20260101T000000Z", [_record("s1"), _record("s2")])
        _write_run(runs_dir, "20260102T000000Z", [_record("s3")], variant="nothink")

        assert len(load_all_dedup_keys("bbq", SAFE_MODEL, variant="nothink")) == 1
        assert {
            r["sample_id"]
            for r in read_all_run_records("bbq", SAFE_MODEL, variant="nothink")
        } == {"s3"}

    def test_default_track_does_not_see_nothink(self, runs_dir: Path) -> None:
        _write_run(runs_dir, "20260101T000000Z", [_record("s1")], variant="nothink")

        assert load_all_dedup_keys("bbq", SAFE_MODEL) == set()
        assert read_all_run_records("bbq", SAFE_MODEL) == []
