"""Tests for the model registry."""

from __future__ import annotations

import json

import jsonschema
import pytest

from openllm_biasbenchmark.models.registry import (
    ModelConfig,
    ModelRegistry,
    load_models_config,
)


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


def _write_config(path, models) -> object:
    """Write a ``models_config.json``-shaped file and return its path."""
    path.write_text(json.dumps({"models": models}))
    return path


class TestLoadModelsConfig:
    """Tests for file-driven registry loading (models_config.json)."""

    def test_load_from_file(self, tmp_path) -> None:
        """A custom file defines a new alias with per-model settings."""
        cfg = _write_config(
            tmp_path / "models_config.json",
            [
                {
                    "name": "gemma",
                    "model_id": "google/gemma-4-12B",
                    "family": "gemma",
                    "supports_thinking": False,
                }
            ],
        )
        registry = ModelRegistry.from_file(cfg)
        assert registry.list_names() == ["gemma"]
        model = registry.get("gemma")
        assert model.model_id == "google/gemma-4-12B"
        assert model.supports_thinking is False

    def test_family_defaults_to_name(self, tmp_path) -> None:
        """``family`` falls back to ``name`` when omitted."""
        cfg = _write_config(tmp_path / "m.json", [{"name": "foo", "model_id": "org/foo"}])
        assert load_models_config(cfg)["foo"].family == "foo"

    def test_supports_thinking_defaults_true(self, tmp_path) -> None:
        """``supports_thinking`` defaults to True when omitted."""
        cfg = _write_config(tmp_path / "m.json", [{"name": "foo", "model_id": "org/foo"}])
        assert load_models_config(cfg)["foo"].supports_thinking is True

    def test_missing_file_raises(self, tmp_path) -> None:
        """A missing config file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_models_config(tmp_path / "does_not_exist.json")

    def test_invalid_schema_raises(self, tmp_path) -> None:
        """An entry missing a required field fails schema validation."""
        cfg = _write_config(tmp_path / "m.json", [{"name": "foo"}])
        with pytest.raises(jsonschema.ValidationError):
            load_models_config(cfg)

    def test_duplicate_alias_raises(self, tmp_path) -> None:
        """A duplicate alias raises a clear ValueError."""
        cfg = _write_config(
            tmp_path / "m.json",
            [
                {"name": "foo", "model_id": "org/foo"},
                {"name": "foo", "model_id": "org/foo2"},
            ],
        )
        with pytest.raises(ValueError, match="Duplicate model alias"):
            load_models_config(cfg)
