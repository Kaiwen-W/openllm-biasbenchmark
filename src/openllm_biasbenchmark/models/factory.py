"""Runner factory — build the right :class:`ModelRunner` for a model config.

Every benchmark pipeline loads the model under test through this helper instead
of hardcoding a backend. The backend is read from
:attr:`~openllm_biasbenchmark.models.registry.ModelConfig.backend`:

* ``"mlx"`` (default) → local Apple-Silicon inference via :class:`MLXModelRunner`.
* ``"api"`` → an OpenAI-compatible endpoint via :class:`APIModelRunner`, using
  ``JUDGE_API_KEY`` / ``JUDGE_BASE_URL`` from the environment.

This mirrors the judge-side routing in
:func:`openllm_biasbenchmark.judging.resolve.resolve_judge_runner`.
"""

from __future__ import annotations

import logging

from openllm_biasbenchmark.models.base import ModelRunner
from openllm_biasbenchmark.models.registry import ModelConfig

logger = logging.getLogger(__name__)


def build_model_runner(model_config: ModelConfig) -> ModelRunner:
    """Construct and load the runner for ``model_config``.

    Imports the backend-specific runner lazily so the MLX stack is not imported
    when only the API backend is used (and vice versa).
    """
    if model_config.backend == "api":
        from openllm_biasbenchmark.models.api_runner import APIModelRunner

        logger.info("Loading API model under test: %s", model_config.model_id)
        runner: ModelRunner = APIModelRunner()
    else:
        from openllm_biasbenchmark.models.mlx_runner import MLXModelRunner

        logger.info("Loading local MLX model under test: %s", model_config.model_id)
        runner = MLXModelRunner()

    runner.load_model(model_config.model_id)
    runner.max_tokens_override = model_config.max_tokens_override
    return runner
