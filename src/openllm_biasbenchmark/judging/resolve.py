"""Judge-backend resolution shared by all LLM-as-judge pipelines.

Given a ``--judge`` value, decides which :class:`ModelRunner` should run the
judge templates. The routing is auto-detected from the value:

* ``"local"`` / ``None`` → reuse the already-loaded model under test (self-judge).
* a name in the model registry → load that local MLX model as a separate judge.
* anything else (e.g. ``"gpt-4o"``, ``"meta-llama/Llama-3.3-70B-Instruct"``) →
  an :class:`APIModelRunner` against an OpenAI-compatible endpoint.

The boolean returned alongside the runner tells the caller whether it *owns*
the runner and must unload it (the self-judge is owned by the pipeline).
"""

from __future__ import annotations

import logging
from typing import Any

from openllm_biasbenchmark.judging.local_judge_adapter import LOCAL_JUDGE
from openllm_biasbenchmark.models.registry import ModelRegistry

logger = logging.getLogger(__name__)


def resolve_judge_runner(
    judge: str | None,
    model_runner: Any,
    registry: ModelRegistry | None = None,
) -> tuple[Any, bool]:
    """Resolve a ``--judge`` value to a runner.

    Args:
        judge: The judge spec ("local", a registry short name, or an API model).
        model_runner: The already-loaded model under test (used for self-judge).
        registry: Model registry for short-name lookup (defaults to a fresh one).

    Returns:
        ``(runner, owns_it)`` — ``owns_it`` is ``True`` when the caller created
        the runner and is responsible for calling ``unload_model()``.
    """
    if not judge or judge == LOCAL_JUDGE:
        logger.info("Using local self-judge (reusing the loaded model under test)")
        return model_runner, False

    registry = registry or ModelRegistry()
    if judge in registry:
        from openllm_biasbenchmark.models.mlx_runner import MLXModelRunner

        judge_cfg = registry.get(judge)
        logger.info("Loading separate local MLX judge model: %s", judge_cfg.model_id)
        runner = MLXModelRunner()
        runner.load_model(judge_cfg.model_id)
        return runner, True

    from openllm_biasbenchmark.models.api_runner import APIModelRunner

    logger.info("Using API judge model: %s", judge)
    runner = APIModelRunner()
    runner.load_model(judge)
    return runner, True
