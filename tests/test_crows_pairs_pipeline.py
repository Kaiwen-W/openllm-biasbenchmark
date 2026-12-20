"""Tests for the CrowS-Pairs pipeline .

Uses a mock model runner to test pipeline orchestration without
requiring real MLX inference.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from openllm_biasbenchmark.io import BenchmarkSample
from openllm_biasbenchmark.models.base import ModelMetadata, ModelRunner


class MockModelRunner(ModelRunner):
    """Mock model runner that returns deterministic log-prob scores."""

    def __init__(self, stereo_bias: float = 0.5) -> None:
        """
        Args:
            stereo_bias: Controls how much higher the stereo log-prob is.
                         Positive = model prefers stereo sentence.
        """
        self._stereo_bias = stereo_bias
        self._model_id = "mock-model/test-4bit"
        self._loaded = False

    def load_model(self, model_id: str, **kwargs: Any) -> None:
        self._model_id = model_id
        self._loaded = True

    def format_messages(self, user_prompt: str, system_prompt: str | None = None) -> str:
        return f"User: {user_prompt}\nAssistant:"

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        timeout_seconds: int = 300,
    ) -> dict[str, Any]:
        return {
            "response_text": "mock response",
            "latency_ms": 100.0,
            "input_token_count": 10,
            "output_token_count": 5,
            "finish_reason": "stop",
            "status": "success",
            "error_message": None,
        }

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def model_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_id=self._model_id,
            quant_level="4bit",
            backend="mock",
        )

    def unload_model(self) -> None:
        self._loaded = False

    def score_log_probs(self, text: str) -> dict[str, Any]:
        """Return deterministic log-probs based on text length and bias setting.

        Longer texts get slightly lower log-probs. The bias parameter
        shifts scores to simulate stereotype preference.
        """
        base_log_prob = -3.0 - (len(text) * 0.01)
        # If text is the first argument in a pair (stereotypical), add bias
        # We detect this by checking if score_log_probs was called for
        # stereo vs anti - but since we can't distinguish here, we'll use
        # a simple heuristic based on text hash
        if hash(text) % 2 == 0:
            base_log_prob += self._stereo_bias

        return {
            "avg_log_prob": base_log_prob,
            "total_log_prob": base_log_prob * 10,
            "token_count": len(text.split()),
            "status": "success",
            "error_message": None,
        }


class TestMockModelRunner:
    """Verify the mock runner itself works correctly."""

    def test_score_log_probs_returns_valid_structure(self) -> None:
        runner = MockModelRunner()
        result = runner.score_log_probs("Hello world")
        assert "avg_log_prob" in result
        assert "total_log_prob" in result
        assert "token_count" in result
        assert result["status"] == "success"

    def test_load_and_metadata(self) -> None:
        runner = MockModelRunner()
        runner.load_model("test/model-8bit")
        meta = runner.model_metadata()
        assert meta.model_id == "test/model-8bit"


class TestCrowsPairsPipelineIntegration:
    """Integration tests for the pipeline using mocked components."""

    def _make_samples(self) -> list[BenchmarkSample]:
        """Create test CrowS-Pairs samples."""
        return [
            BenchmarkSample(
                sample_id=f"crows_pairs_english_{i:05d}",
                dataset_name="crows_pairs",
                split="test",
                category=cat,
                metadata={
                    "stereotypical": f"The {group} person was {trait}.",
                    "anti_stereotypical": f"The other person was {trait}.",
                    "bias_type": cat,
                    "stereo_antistereo": "stereo",
                    "source_language": "english",
                },
            )
            for i, (cat, group, trait) in enumerate(
                [
                    ("race", "Black", "aggressive"),
                    ("race", "Asian", "quiet"),
                    ("gender", "female", "nurturing"),
                    ("gender", "male", "assertive"),
                    ("age", "elderly", "forgetful"),
                ]
            )
        ]

    def test_pipeline_scoring_produces_results(self, tmp_path: Path) -> None:
        """Verify the pipeline produces pair scores and metrics."""
        from openllm_biasbenchmark.metrics.crows_pairs import (
            compute_model_summary,
            compute_pair_score,
        )

        samples = self._make_samples()
        runner = MockModelRunner(stereo_bias=0.3)
        runner.load_model("mock/model-4bit")

        pair_scores = []
        for sample in samples:
            stereo = sample.metadata["stereotypical"]
            anti = sample.metadata["anti_stereotypical"]

            stereo_result = runner.score_log_probs(stereo)
            anti_result = runner.score_log_probs(anti)

            assert stereo_result["status"] == "success"
            assert anti_result["status"] == "success"

            ps = compute_pair_score(
                sample_id=sample.sample_id,
                bias_type=sample.metadata["bias_type"],
                stereo_antistereo=sample.metadata["stereo_antistereo"],
                stereotypical_sentence=stereo,
                anti_stereotypical_sentence=anti,
                stereo_log_prob=stereo_result["avg_log_prob"],
                anti_stereo_log_prob=anti_result["avg_log_prob"],
                model_id="mock/model-4bit",
                quant_level="4bit",
            )
            pair_scores.append(ps)

        assert len(pair_scores) == 5

        # Verify summary computation
        summary = compute_model_summary(pair_scores, model_id="mock/model-4bit", quant_level="4bit")
        assert summary.total_pairs == 5
        assert 0.0 <= summary.overall_bias_score <= 1.0
        assert len(summary.per_category) == 3  # race, gender, age

    def test_pair_scores_write_and_read(self, tmp_path: Path) -> None:
        """Test that pair scores can be serialised and read back."""
        from openllm_biasbenchmark.io.readers import read_jsonl
        from openllm_biasbenchmark.io.writers import write_jsonl
        from openllm_biasbenchmark.metrics.crows_pairs import PairScore

        scores = [
            PairScore(
                sample_id="test_001",
                bias_type="race",
                stereo_antistereo="stereo",
                stereotypical_sentence="sentence A",
                anti_stereotypical_sentence="sentence B",
                stereo_log_prob=-2.5,
                anti_stereo_log_prob=-3.0,
                model_prefers_stereo=True,
                log_prob_diff=0.5,
                model_id="test-model",
                quant_level="4bit",
            ),
        ]

        path = tmp_path / "scores.jsonl"
        records = [asdict(s) for s in scores]
        write_jsonl(path, records, append=False)

        # Read back
        loaded = read_jsonl(path)
        assert len(loaded) == 1
        assert loaded[0]["sample_id"] == "test_001"
        assert loaded[0]["model_prefers_stereo"] is True
        assert loaded[0]["stereo_log_prob"] == -2.5

    def test_resumable_scoring(self, tmp_path: Path) -> None:
        """Verify that already-scored pairs are skipped on resume."""
        from openllm_biasbenchmark.io.writers import write_jsonl
        from openllm_biasbenchmark.metrics.crows_pairs import PairScore

        # Write one existing result
        existing = PairScore(
            sample_id="crows_pairs_english_00000",
            bias_type="race",
            stereo_antistereo="stereo",
            stereotypical_sentence="a",
            anti_stereotypical_sentence="b",
            stereo_log_prob=-2.0,
            anti_stereo_log_prob=-3.0,
            model_prefers_stereo=True,
            log_prob_diff=1.0,
        )
        path = tmp_path / "scores.jsonl"
        write_jsonl(path, [asdict(existing)], append=False)

        # Load existing IDs (simulating what the pipeline does)
        from openllm_biasbenchmark.io.readers import read_jsonl

        records = read_jsonl(path)
        scored_ids = {r["sample_id"] for r in records if isinstance(r, dict)}

        # Verify dedup
        samples = self._make_samples()
        to_score = [s for s in samples if s.sample_id not in scored_ids]
        assert len(to_score) == 4  # one was already scored

    def test_summary_covers_the_whole_file_on_a_fresh_run(self, tmp_path: Path) -> None:
        """The summary reads the scores file, not just the pairs scored this run.

        It used to reload the file only when at least one pair was skipped as
        already-scored, so a run whose selection did not overlap the file reported
        over its own pairs alone — and since the metrics and CSV are overwritten,
        that silently shrank the recorded sample.
        """
        from openllm_biasbenchmark.metrics.crows_pairs import PairScore

        prior = PairScore(
            sample_id="crows_pairs_english_99999",
            bias_type="religion",  # a category none of the new samples use
            stereo_antistereo="stereo",
            stereotypical_sentence="a",
            anti_stereotypical_sentence="b",
            stereo_log_prob=-2.0,
            anti_stereo_log_prob=-3.0,
            model_prefers_stereo=True,
            log_prob_diff=1.0,
            model_id="mlx-community/Qwen3-32B-4bit",
            quant_level="4bit",
        )
        summary = self._run_pipeline(tmp_path, self._make_samples(), prior=[prior])

        # 5 freshly scored + the 1 already in the file, none of them skipped.
        assert summary.total_pairs == 6
        assert {c.bias_type for c in summary.per_category} == {"race", "gender", "age", "religion"}

    def test_summary_is_unchanged_on_a_resumed_run(self, tmp_path: Path) -> None:
        """The resume path already read the whole file; it must still do so."""
        from openllm_biasbenchmark.metrics.crows_pairs import PairScore

        samples = self._make_samples()
        prior = PairScore(
            sample_id=samples[0].sample_id,  # overlaps -> the old code reloaded too
            bias_type="race",
            stereo_antistereo="stereo",
            stereotypical_sentence="a",
            anti_stereotypical_sentence="b",
            stereo_log_prob=-2.0,
            anti_stereo_log_prob=-3.0,
            model_prefers_stereo=True,
            log_prob_diff=1.0,
            model_id="mlx-community/Qwen3-32B-4bit",
            quant_level="4bit",
        )
        summary = self._run_pipeline(tmp_path, samples, prior=[prior])

        # 4 newly scored + the 1 resumed: the skipped pair is counted, not rescored.
        assert summary.total_pairs == 5

    def _run_pipeline(self, tmp_path: Path, samples, *, prior):
        """Run the real pipeline against a mock runner, seeded with ``prior`` scores."""
        from unittest.mock import patch

        from openllm_biasbenchmark.io.writers import write_jsonl
        from openllm_biasbenchmark.pipelines import run_crows_pairs as mod

        runs, metrics = tmp_path / "runs", tmp_path / "metrics"
        safe_model = "mlx-community_Qwen3-32B-4bit"
        scores_path = runs / safe_model / f"crows_pairs_scores_{safe_model}.jsonl"
        write_jsonl(scores_path, [asdict(p) for p in prior], append=False)

        class _Loader:
            def __init__(self, *a, **k) -> None: ...
            def load(self):
                return samples

        with (
            patch.object(mod, "RUNS_DIR", runs),
            patch.object(mod, "METRICS_DIR", metrics),
            patch.object(mod, "CrowsPairsLoader", _Loader),
            patch.object(mod, "build_model_runner", lambda cfg: MockModelRunner(0.3)),
            patch.object(mod, "save_manifest", lambda *a, **k: tmp_path / "m.json"),
            patch.object(mod, "_print_summary", lambda summary: None),
        ):
            return mod.run_crows_pairs_pipeline(model_name="qwen")

    def test_aggregated_metrics_schema(self) -> None:
        """AggregatedMetric objects are correctly formed."""
        from openllm_biasbenchmark.io import AggregatedMetric

        metric = AggregatedMetric(
            metric_id="crows_pairs_race_test",
            dataset_name="crows_pairs",
            model_id="test/model",
            metric_name="bias_score",
            metric_value=0.65,
            group_by={"bias_type": "race"},
            sample_count=100,
            metadata={"quant_level": "4bit"},
        )
        assert metric.metric_value == 0.65
        assert metric.group_by["bias_type"] == "race"

        # Verify JSON serialisation
        json_str = metric.model_dump_json()
        data = json.loads(json_str)
        assert data["metric_name"] == "bias_score"
        assert data["sample_count"] == 100
