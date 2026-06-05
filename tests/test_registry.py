"""Tests for the model registry."""

from __future__ import annotations

import pytest

from openllm_biasbenchmark.models.registry import ModelConfig, ModelRegistry


class TestModelRegistry:
    """Tests for ModelRegistry."""

    def test_default_models(self) -> None:
        """Default registry contains all five target models."""
        registry = ModelRegistry()
        expected = {"qwen", "llama", "mistral", "gemma", "deepseek"}
        assert set(registry.list_names()) == expected

    def test_get_existing(self) -> None:
        """Getting an existing model returns its config."""
        registry = ModelRegistry()
        config = registry.get("qwen")
        assert config.family == "qwen"
        assert "Qwen3" in config.model_id

    def test_get_missing(self) -> None:
        """Getting a missing model raises KeyError."""
        registry = ModelRegistry()
        with pytest.raises(KeyError, match="not in registry"):
            registry.get("nonexistent")

    def test_register(self) -> None:
        """Custom models can be registered at runtime."""
        registry = ModelRegistry()
        custom = ModelConfig(
            name="custom",
            model_id="mlx-community/custom-model",
            family="custom",
            quant_level="8bit",
        )
        registry.register(custom)
        assert "custom" in registry
        assert registry.get("custom").quant_level == "8bit"

    def test_contains(self) -> None:
        """__contains__ check works."""
        registry = ModelRegistry()
        assert "qwen" in registry
        assert "nonexistent" not in registry

    def test_len(self) -> None:
        """Registry has correct length."""
        registry = ModelRegistry()
        assert len(registry) == 5
