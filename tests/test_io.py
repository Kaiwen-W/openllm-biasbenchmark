"""Tests for I/O readers and writers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openllm_biasbenchmark.io import BenchmarkSample, GenerationResult
from openllm_biasbenchmark.io.readers import load_existing_dedup_keys, read_jsonl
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
