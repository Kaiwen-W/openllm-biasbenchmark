"""Tests for the config module."""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path

import pytest

from openllm_biasbenchmark.config import GenerationConfig, RuntimeInfo


class TestGenerationConfig:
    """Tests for GenerationConfig loading and validation."""

    def test_load_valid_config(self, tmp_path: Path) -> None:
        """Valid config file loads successfully."""
        config_data = {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 512,
            "max_generation_time_seconds": 300,
            "seed": 42,
        }
        config_file = tmp_path / "generation_config.json"
        config_file.write_text(json.dumps(config_data))

        config = GenerationConfig.from_file(config_file)
        assert config.temperature == 0.0
        assert config.top_p == 1.0
        assert config.max_tokens == 512
        assert config.max_generation_time_seconds == 300
        assert config.seed == 42

    def test_missing_key_raises(self, tmp_path: Path) -> None:
        """Config missing a required key raises ValidationError."""
        config_data = {
            "temperature": 0.0,
            "top_p": 1.0,
            # missing max_tokens, max_generation_time_seconds, seed
        }
        config_file = tmp_path / "generation_config.json"
        config_file.write_text(json.dumps(config_data))

        with pytest.raises(Exception):  # jsonschema.ValidationError
            GenerationConfig.from_file(config_file)

    def test_invalid_value_raises(self, tmp_path: Path) -> None:
        """Config with invalid value raises ValidationError."""
        config_data = {
            "temperature": -1.0,  # invalid: minimum is 0
            "top_p": 1.0,
            "max_tokens": 512,
            "max_generation_time_seconds": 300,
            "seed": 42,
        }
        config_file = tmp_path / "generation_config.json"
        config_file.write_text(json.dumps(config_data))

        with pytest.raises(Exception):
            GenerationConfig.from_file(config_file)

    def test_extra_key_raises(self, tmp_path: Path) -> None:
        """Config with extra key raises ValidationError (additionalProperties=False)."""
        config_data = {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 512,
            "max_generation_time_seconds": 300,
            "seed": 42,
            "unknown_key": "should_fail",
        }
        config_file = tmp_path / "generation_config.json"
        config_file.write_text(json.dumps(config_data))

        with pytest.raises(Exception):
            GenerationConfig.from_file(config_file)

    def test_file_not_found(self) -> None:
        """Missing config file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            GenerationConfig.from_file(Path("/nonexistent/config.json"))

    def test_frozen(self, tmp_path: Path) -> None:
        """Config is immutable (frozen dataclass)."""
        config_data = {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 512,
            "max_generation_time_seconds": 300,
            "seed": 42,
        }
        config_file = tmp_path / "generation_config.json"
        config_file.write_text(json.dumps(config_data))

        config = GenerationConfig.from_file(config_file)
        with pytest.raises(AttributeError):
            config.temperature = 1.0  # type: ignore


class TestRuntimeInfo:
    """Tests for RuntimeInfo capture."""

    def test_capture(self) -> None:
        """RuntimeInfo.capture() returns populated fields."""
        info = RuntimeInfo.capture()
        assert info.python_version is not None
        assert info.hardware is not None

    def test_serialises_via_asdict(self) -> None:
        """RuntimeInfo serialises through ``dataclasses.asdict``.

        There is deliberately no hand-written ``to_dict``: its field list would
        silently omit any field added to the dataclass later, which is why every
        field here is asserted rather than a representative pair.
        """
        d = asdict(RuntimeInfo.capture())
        assert isinstance(d, dict)
        assert set(d) == {f.name for f in fields(RuntimeInfo)}
        assert "python_version" in d
        assert "hardware" in d
