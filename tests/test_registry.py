"""Tests for the model registry."""

from __future__ import annotations

import pytest

from openllm_biasbenchmark.models.registry import ModelConfig, ModelRegistry


class TestModelRegistry:
    """Tests for ModelRegistry."""

    def test_default_models(self) -> None:
        """Default registry contains all target models."""
        registry = ModelRegistry()
        expected = {"qwen", "qwen35-27b", "llama", "llama-api", "mistral", "gemma", "deepseek"}
        assert set(registry.list_names()) == expected

    def test_api_backend_model(self) -> None:
        """The API-served Llama is registered with the api backend."""
        registry = ModelRegistry()
        config = registry.get("llama-api")
        assert config.backend == "api"
        assert config.model_id == "meta-llama/Llama-3.3-70B-Instruct"
        # Local models default to the mlx backend.
        assert registry.get("llama").backend == "mlx"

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
        assert len(registry) == 7
