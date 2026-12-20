"""Tests for manifest creation."""

from __future__ import annotations

import json
from pathlib import Path

from openllm_biasbenchmark.config import GenerationConfig
from openllm_biasbenchmark.utils.manifest import create_manifest, save_manifest


class TestManifest:
    """Tests for experiment manifest creation and saving."""

    def _make_gen_config(self, tmp_path: Path) -> GenerationConfig:
        config_data = {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 512,
            "max_generation_time_seconds": 300,
            "seed": 42,
        }
        config_file = tmp_path / "gen_config.json"
        config_file.write_text(json.dumps(config_data))
        return GenerationConfig.from_file(config_file)

    def test_create_manifest(self, tmp_path: Path) -> None:
        """Manifest is created with all required fields."""
        gen_config = self._make_gen_config(tmp_path)
        manifest = create_manifest(
            experiment_name="test_experiment",
            model_id="mlx-community/test-model",
            quant_level="4bit",
            dataset_name="test_dataset",
            prompt_template_id="tmpl_v1",
            gen_config=gen_config,
        )
        assert manifest.experiment_name == "test_experiment"
        assert manifest.model_id == "mlx-community/test-model"
        assert manifest.seed == 42
        assert manifest.package_versions["pydantic"]
        assert manifest.generation_config["temperature"] == 0.0

    def test_save_manifest(self, tmp_path: Path) -> None:
        """Manifest saves to disk as valid JSON."""
        gen_config = self._make_gen_config(tmp_path)
        manifest = create_manifest(
            experiment_name="test_save",
            model_id="test/model",
            quant_level="4bit",
            dataset_name="test",
            prompt_template_id="tmpl_v1",
            gen_config=gen_config,
        )
        path = save_manifest(manifest, output_dir=tmp_path / "manifests")
        assert path.exists()

        loaded = json.loads(path.read_text())
        assert loaded["experiment_name"] == "test_save"
        assert loaded["generation_config"]["seed"] == 42
