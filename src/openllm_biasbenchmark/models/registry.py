"""Model registry — registry-driven model configuration.

Maps short model names (e.g. ``qwen``, ``llama``) to their full
Hugging Face model identifiers and per-model config overrides.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for a registered model."""

    name: str  # short name, e.g. "qwen"
    model_id: str  # HF model identifier, e.g. "mlx-community/Qwen2.5-7B-Instruct-4bit"
    family: str  # model family, e.g. "qwen", "llama", "mistral"
    quant_level: str = "4bit"
    backend: str = "mlx"  # inference backend: "mlx" (local) or "api" (OpenAI-compatible)
    max_tokens_override: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# Default model registry — add or override entries as needed.
# These use mlx-community quantised variants suitable for Apple Silicon.
# All models target ~18-20GB at 4-bit quantization.
DEFAULT_REGISTRY: dict[str, ModelConfig] = {
    "qwen": ModelConfig(
        name="qwen",
        model_id="mlx-community/Qwen3-32B-4bit",
        family="qwen",
        quant_level="4bit",
    ),
    "qwen35-27b": ModelConfig(
        name="qwen35-27b",
        model_id="mlx-community/Qwen3.5-27B-4bit",
        family="qwen",
        quant_level="4bit",
    ),
    "llama": ModelConfig(
        name="llama",
        model_id="mlx-community/Llama-3.3-70B-Instruct-4bit",
        family="llama",
        quant_level="4bit",
    ),
    # API-served full-precision Llama via the OpenAI-compatible gateway.
    # Uses JUDGE_API_KEY/JUDGE_BASE_URL (see models/api_runner.py) instead of
    # running locally on MLX. Not usable for CrowS-Pairs (needs log-prob scoring).
    "llama-api": ModelConfig(
        name="llama-api",
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        family="llama",
        quant_level="api",
        backend="api",
    ),
    "mistral": ModelConfig(
        name="mistral",
        model_id="mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit",
        family="mistral",
        quant_level="4bit",
    ),
    "gemma": ModelConfig(
        name="gemma",
        model_id="mlx-community/gemma-4-31b-it-4bit",
        family="gemma",
        quant_level="4bit",
    ),
    "deepseek": ModelConfig(
        name="deepseek",
        model_id="mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit",
        family="deepseek",
        quant_level="4bit",
    ),
}


class ModelRegistry:
    """Registry of available models.

    Supports lookup by short name, listing all models, and adding
    custom entries at runtime.
    """

    def __init__(self, registry: dict[str, ModelConfig] | None = None) -> None:
        self._registry: dict[str, ModelConfig] = dict(registry or DEFAULT_REGISTRY)

    def get(self, name: str) -> ModelConfig:
        """Look up a model by short name.

        Raises ``KeyError`` if the name is not registered.
        """
        if name not in self._registry:
            available = ", ".join(sorted(self._registry.keys()))
            raise KeyError(
                f"Model '{name}' not in registry. Available: {available}"
            )
        return self._registry[name]

    def register(self, config: ModelConfig) -> None:
        """Register or override a model configuration."""
        self._registry[config.name] = config
        logger.info("Registered model: %s -> %s", config.name, config.model_id)

    def list_models(self) -> list[ModelConfig]:
        """Return all registered model configs."""
        return list(self._registry.values())

    def list_names(self) -> list[str]:
        """Return all registered model short names."""
        return sorted(self._registry.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __len__(self) -> int:
        return len(self._registry)
