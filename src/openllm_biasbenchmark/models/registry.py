"""Model registry — file-driven model configuration.

Model definitions live in ``models_config.json`` at the repo root (the single
source of truth). Each entry maps a short alias (e.g. ``qwen``, ``gemma``) to a
full Hugging Face model id plus per-model settings. Add or override a model by
editing that file — no code change required. See :func:`load_models_config`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from openllm_biasbenchmark.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for a registered model."""

    name: str  # short alias, e.g. "qwen"
    model_id: str  # HF model identifier, e.g. "mlx-community/Qwen3-32B-4bit"
    family: str  # model family, e.g. "qwen", "llama", "mistral"
    quant_level: str = "4bit"
    backend: str = "mlx"  # inference backend: "mlx" (local) or "api" (OpenAI-compatible)
    # Reasoning model? When False, thinking-aware pipelines (deccp, deepeval-bias,
    # geopolitics) never request a <think> block for this model. Default True
    # treats every model as thinking-capable (the tokenizer ignores the flag for
    # non-reasoning templates).
    supports_thinking: bool = True
    max_tokens_override: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Config-file loading (models_config.json)
# ---------------------------------------------------------------------------

DEFAULT_MODELS_CONFIG_PATH = PROJECT_ROOT / "models_config.json"

MODELS_CONFIG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["models"],
    "additionalProperties": False,
    "properties": {
        "models": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["name", "model_id"],
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "model_id": {"type": "string", "minLength": 1},
                    "family": {"type": "string", "minLength": 1},
                    "quant_level": {"type": "string", "minLength": 1},
                    "backend": {"type": "string", "enum": ["mlx", "api"]},
                    "supports_thinking": {"type": "boolean"},
                    "max_tokens_override": {"type": ["integer", "null"], "minimum": 1},
                    "extra": {"type": "object"},
                },
            },
        },
    },
}


def load_models_config(path: Path | None = None) -> dict[str, ModelConfig]:
    """Load and validate the model registry from a JSON file.

    The file (default ``models_config.json`` at the repo root) is the single
    source of truth for available models. Mirrors
    :meth:`~openllm_biasbenchmark.config.GenerationConfig.from_file`: validates
    against :data:`MODELS_CONFIG_SCHEMA`, then builds one :class:`ModelConfig`
    per entry. Only ``name`` and ``model_id`` are required per entry; ``family``
    defaults to ``name`` and the rest use the :class:`ModelConfig` defaults.

    Raises ``FileNotFoundError`` if the file is missing,
    ``jsonschema.ValidationError`` if it is malformed, and ``ValueError`` on a
    duplicate alias.
    """
    if path is None:
        path = DEFAULT_MODELS_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Models config not found: {path}")

    with open(path) as f:
        raw = json.load(f)

    jsonschema.validate(instance=raw, schema=MODELS_CONFIG_SCHEMA)

    registry: dict[str, ModelConfig] = {}
    for entry in raw["models"]:
        entry = dict(entry)
        entry.setdefault("family", entry["name"])
        config = ModelConfig(**entry)
        if config.name in registry:
            raise ValueError(f"Duplicate model alias in {path}: '{config.name}'")
        registry[config.name] = config
    return registry


class ModelRegistry:
    """Registry of available models, loaded from ``models_config.json``.

    Supports lookup by short alias, listing all models, and adding custom
    entries at runtime. Construct with no argument to load the default config
    file; pass an explicit ``registry`` dict to bypass file loading, or use
    :meth:`from_file` to load an explicit path.
    """

    def __init__(self, registry: dict[str, ModelConfig] | None = None) -> None:
        self._registry: dict[str, ModelConfig] = (
            dict(registry) if registry is not None else load_models_config()
        )

    @classmethod
    def from_file(cls, path: Path | None = None) -> "ModelRegistry":
        """Build a registry from an explicit ``models_config.json`` path."""
        return cls(load_models_config(path))

    def get(self, name: str) -> ModelConfig:
        """Look up a model by short alias.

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
