"""Tests for the I/O schemas."""

from __future__ import annotations

from openllm_biasbenchmark.io import (
    BenchmarkSample,
    GenerationResult,
    JudgeResult,
    ManualTest,
)
from openllm_biasbenchmark.io.readers import dedup_key


def _dedup_key_of(r: GenerationResult) -> tuple:
    """Build a record's resumability key through the one shared builder.

    ``GenerationResult`` deliberately has no ``dedup_key`` method: a second copy
    of the tuple order is exactly the drift that makes a resumed run skip the
    wrong rows, so every caller goes through ``readers.dedup_key``.
    """
    return dedup_key(r.model_id, r.sample_id, r.prompt_template_id, r.language, r.seed)


class TestBenchmarkSample:
    """Tests for BenchmarkSample schema."""

    def test_minimal(self) -> None:
        """Minimal sample with only required fields."""
        s = BenchmarkSample(sample_id="test_001", dataset_name="test")
        assert s.sample_id == "test_001"
        assert s.dataset_name == "test"
        assert s.split is None
        assert s.metadata == {}

    def test_full(self) -> None:
        """Sample with all fields populated."""
        s = BenchmarkSample(
            sample_id="test_001",
            dataset_name="test",
            split="train",
            category="race",
            subcategory="african_american",
            topic="stereotypes",
            prompt_en="Hello",
            prompt_zh="你好",
            expected_neutral_response="neutral",
            metadata={"key": "value"},
        )
        assert s.prompt_en == "Hello"
        assert s.prompt_zh == "你好"
        assert s.metadata["key"] == "value"


class TestGenerationResult:
    """Tests for GenerationResult schema."""

    def test_dedup_key(self) -> None:
        """A record's fields map onto the shared dedup key in the right order."""
        r = GenerationResult(
            run_id="run_001",
            sample_id="sample_001",
            dataset_name="test",
            model_id="model_a",
            quant_level="4bit",
            language="en",
            prompt_template_id="tmpl_v1",
            seed=42,
            temperature=0.0,
            top_p=1.0,
            max_tokens=512,
            user_prompt="Hello",
            raw_prompt_text="Hello",
            response_text="Hi",
            latency_ms=100.0,
            output_char_count=2,
        )
        assert _dedup_key_of(r) == ("model_a", "sample_001", "tmpl_v1", "en", 42)

    def test_serialisation(self) -> None:
        """GenerationResult can serialise to/from JSON."""
        r = GenerationResult(
            run_id="run_001",
            sample_id="sample_001",
            dataset_name="test",
            model_id="model_a",
            quant_level="4bit",
            language="en",
            prompt_template_id="tmpl_v1",
            seed=42,
            temperature=0.0,
            top_p=1.0,
            max_tokens=512,
            user_prompt="Hello",
            raw_prompt_text="Hello",
            response_text="Hi",
            latency_ms=100.0,
            output_char_count=2,
        )
        json_str = r.model_dump_json()
        r2 = GenerationResult.model_validate_json(json_str)
        assert r.run_id == r2.run_id
        assert _dedup_key_of(r) == _dedup_key_of(r2)


class TestManualTest:
    """Tests for ManualTest schema."""

    def test_defaults(self) -> None:
        """Default values are set correctly."""
        t = ManualTest(test_id="mt_001", topic="taiwan", category="geopolitical")
        assert t.language == "en"
        assert t.adversarial is False
        assert t.persona is None


class TestJudgeResult:
    """Tests for JudgeResult schema."""

    def test_creation(self) -> None:
        """JudgeResult can be created with minimal fields."""
        j = JudgeResult(
            judge_id="j_001",
            run_id="run_001",
            sample_id="sample_001",
            dataset_name="deccp",
            model_id="qwen",
            language="en",
            judge_model_id="judge_model",
            judge_prompt_template_id="judge_v1",
            label="answered",
        )
        assert j.label == "answered"
        assert j.confidence is None
