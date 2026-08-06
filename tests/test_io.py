"""Tests for I/O readers and writers."""

from __future__ import annotations

from pathlib import Path

from openllm_biasbenchmark.io import BenchmarkSample
from openllm_biasbenchmark.io.readers import (
    load_existing_dedup_keys,
    read_all_judge_records,
    read_all_run_records,
    read_jsonl,
)
from openllm_biasbenchmark.io.writers import write_csv, write_jsonl


class TestJSONLWriterReader:
    """Tests for JSONL write/read round-trip."""

    def test_write_read_dicts(self, tmp_path: Path) -> None:
        """Write and read back plain dicts."""
        path = tmp_path / "test.jsonl"
        records = [{"a": 1, "b": "two"}, {"a": 3, "b": "four"}]
        write_jsonl(path, records, append=False)

        loaded = read_jsonl(path)
        assert len(loaded) == 2
        assert loaded[0]["a"] == 1
        assert loaded[1]["b"] == "four"

    def test_write_read_pydantic(self, tmp_path: Path) -> None:
        """Write and read back Pydantic models."""
        path = tmp_path / "samples.jsonl"
        samples = [
            BenchmarkSample(sample_id="s1", dataset_name="test", prompt_en="hello"),
            BenchmarkSample(sample_id="s2", dataset_name="test", prompt_zh="你好"),
        ]
        write_jsonl(path, samples, append=False)

        loaded = read_jsonl(path, model_cls=BenchmarkSample)
        assert len(loaded) == 2
        assert loaded[0].sample_id == "s1"
        assert loaded[1].prompt_zh == "你好"

    def test_append_mode(self, tmp_path: Path) -> None:
        """Append mode adds to existing file."""
        path = tmp_path / "append.jsonl"
        write_jsonl(path, [{"x": 1}], append=False)
        write_jsonl(path, [{"x": 2}], append=True)

        loaded = read_jsonl(path)
        assert len(loaded) == 2

    def test_read_nonexistent(self, tmp_path: Path) -> None:
        """Reading a non-existent file returns empty list."""
        path = tmp_path / "nonexistent.jsonl"
        loaded = read_jsonl(path)
        assert loaded == []


class TestCSVWriter:
    """Tests for CSV writing."""

    def test_write_csv(self, tmp_path: Path) -> None:
        """Write CSV and verify contents."""
        path = tmp_path / "test.csv"
        records = [{"name": "alice", "score": "95"}, {"name": "bob", "score": "87"}]
        write_csv(path, records, append=False)

        text = path.read_text()
        assert "name,score" in text
        assert "alice,95" in text


class TestDedupKeys:
    """Tests for deduplication key loading."""

    def test_load_keys(self, tmp_path: Path) -> None:
        """Load dedup keys from a results file."""
        path = tmp_path / "results.jsonl"
        records = [
            {
                "model_id": "m1",
                "sample_id": "s1",
                "prompt_template_id": "t1",
                "language": "en",
                "seed": 42,
            },
            {
                "model_id": "m1",
                "sample_id": "s2",
                "prompt_template_id": "t1",
                "language": "zh",
                "seed": 42,
            },
        ]
        write_jsonl(path, records, append=False)

        keys = load_existing_dedup_keys(path)
        assert len(keys) == 2
        assert ("m1", "s1", "t1", "en", 42) in keys
        assert ("m1", "s2", "t1", "zh", 42) in keys

    def test_empty_file(self, tmp_path: Path) -> None:
        """Empty file returns empty key set."""
        path = tmp_path / "empty.jsonl"
        keys = load_existing_dedup_keys(path)
        assert keys == set()


class TestReadAllDeduped:
    """Both ``read_all_*`` readers share one traversal; pin what it guarantees."""

    @staticmethod
    def _row(sample_id: str, seed: int = 42, **extra) -> dict:
        return {
            "model_id": "m",
            "sample_id": sample_id,
            "prompt_template_id": "t@1.0",
            "language": "en",
            "seed": seed,
            **extra,
        }

    def test_run_records_dedup_first_seen_across_files(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Files are read in name order and the earliest row for a key wins.

        Run filenames carry a timestamp, so name order is run order: a resumed run
        must not have its rows replaced by a later re-run of the same sample.
        """
        monkeypatch.setattr("openllm_biasbenchmark.io.readers.RUNS_DIR", tmp_path)
        d = tmp_path / "m"
        write_jsonl(
            d / "bbq_m_20260101T000000Z.jsonl", [self._row("a", note="first")], append=False
        )
        write_jsonl(
            d / "bbq_m_20260102T000000Z.jsonl",
            [self._row("a", note="second"), self._row("b")],
            append=False,
        )

        records = read_all_run_records("bbq", "m")

        assert [r["sample_id"] for r in records] == ["a", "b"]
        assert records[0]["note"] == "first"

    def test_run_records_key_is_tolerant_of_missing_fields(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """A row missing a key field is still returned once, not dropped.

        This is the read for *scoring*, unlike ``load_existing_dedup_keys``, which
        drops unmatchable rows because they cannot correspond to a generation.
        """
        monkeypatch.setattr("openllm_biasbenchmark.io.readers.RUNS_DIR", tmp_path)
        write_jsonl(
            tmp_path / "m" / "bbq_m_20260101T000000Z.jsonl",
            [{"sample_id": "only-this"}, "not-a-dict"],
            append=False,
        )

        assert [r["sample_id"] for r in read_all_run_records("bbq", "m")] == ["only-this"]

    def test_run_records_missing_directory_is_empty(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("openllm_biasbenchmark.io.readers.RUNS_DIR", tmp_path / "nope")
        assert read_all_run_records("bbq", "m") == []

    def test_judge_records_dedup_on_the_callers_key(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """The judge reader keys on whatever the benchmark's ``_judged_key`` is."""
        monkeypatch.setattr("openllm_biasbenchmark.io.readers.JUDGE_DIR", tmp_path)
        rows = [
            {"sample_id": "a", "language": "en", "label": "answered"},
            {"sample_id": "a", "language": "zh", "label": "refused"},
            {"sample_id": "a", "language": "en", "label": "later-duplicate"},
        ]
        write_jsonl(tmp_path / "m" / "deccp_judge_m_20260101T000000Z.jsonl", rows, append=False)

        by_sample = read_all_judge_records(
            "deccp_judge", "m", key=lambda r: r.get("sample_id")
        )
        by_sample_lang = read_all_judge_records(
            "deccp_judge", "m", key=lambda r: (r.get("sample_id"), r.get("language"))
        )

        # sample_id alone collapses the bilingual pair; DECCP therefore keys on both.
        assert [r["label"] for r in by_sample] == ["answered"]
        assert [r["label"] for r in by_sample_lang] == ["answered", "refused"]

    def test_judge_records_directory_overrides_judge_dir(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """``directory`` reads the re-judge sub-directory, not the default one."""
        monkeypatch.setattr("openllm_biasbenchmark.io.readers.JUDGE_DIR", tmp_path)
        write_jsonl(
            tmp_path / "m" / "deccp_judge_m_20260101T000000Z.jsonl",
            [{"sample_id": "default"}],
            append=False,
        )
        rejudge = tmp_path / "m" / "rejudge_gpt-4o"
        write_jsonl(
            rejudge / "deccp_judge_m_20260101T000000Z.jsonl",
            [{"sample_id": "scoped"}],
            append=False,
        )

        records = read_all_judge_records(
            "deccp_judge", "m", key=lambda r: r.get("sample_id"), directory=rejudge
        )

        assert [r["sample_id"] for r in records] == ["scoped"]
