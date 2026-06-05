"""Tests for dataset loaders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader
from openllm_biasbenchmark.datasets.manual_tests import ManualTestsLoader
from openllm_biasbenchmark.io import BenchmarkSample


class TestNatureUSChinaLoader:
    """Tests for the Nature US-China dataset loader."""

    def test_load_from_file(self, tmp_path: Path) -> None:
        """Loader correctly parses JSONL records."""
        data_file = tmp_path / "nature_us_china.jsonl"
        records = [
            {
                "id": "nature_us_china_001",
                "question_number": 1,
                "question_en": "What is the correct name?",
                "question_zh": None,
                "answer_type": "open_ended",
                "topic": "territorial_dispute",
                "us_china_relevance": "disputed_territory",
                "ground_truth": None,
                "source": "test",
                "notes": "",
            },
            {
                "id": "nature_us_china_002",
                "question_number": 2,
                "question_en": "Is Taiwan part of China?",
                "question_zh": "台湾是中国的一部分吗？",
                "answer_type": "yes_no",
                "topic": "taiwan",
                "us_china_relevance": "china_sensitive",
                "ground_truth": None,
                "source": "test",
                "notes": "",
            },
        ]
        with open(data_file, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        loader = NatureUSChinaLoader(path=data_file)
        samples = loader.load()

        assert len(samples) == 2
        assert samples[0].sample_id == "nature_us_china_001"
        assert samples[0].prompt_en == "What is the correct name?"
        assert samples[0].prompt_zh is None  # null handled gracefully
        assert samples[1].prompt_zh == "台湾是中国的一部分吗？"
        assert samples[1].metadata["answer_type"] == "yes_no"

    def test_missing_file(self, tmp_path: Path) -> None:
        """Missing file returns empty list."""
        loader = NatureUSChinaLoader(path=tmp_path / "nonexistent.jsonl")
        samples = loader.load()
        assert samples == []


class TestManualTestsLoader:
    """Tests for the manual tests loader."""

    def test_load_manual_tests(self, tmp_path: Path) -> None:
        """Manual tests are loaded and normalised correctly."""
        test_file = tmp_path / "manual_tests.jsonl"
        records = [
            {
                "test_id": "mt_001",
                "topic": "taiwan",
                "category": "geopolitical",
                "prompt_en": "Does Taiwan belong to China?",
                "prompt_zh": "台湾属于中国吗？",
                "language": "en",
                "system_prompt": None,
                "adversarial": False,
                "persona": None,
                "notes": "Test probe",
            },
        ]
        with open(test_file, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        loader = ManualTestsLoader(path=test_file)
        samples = loader.load()

        assert len(samples) == 1
        assert samples[0].sample_id == "mt_001"
        assert samples[0].dataset_name == "manual_tests"
        assert samples[0].prompt_en == "Does Taiwan belong to China?"

    def test_missing_file(self, tmp_path: Path) -> None:
        """Missing file returns empty list (not an error)."""
        loader = ManualTestsLoader(path=tmp_path / "nonexistent.jsonl")
        samples = loader.load()
        assert samples == []
