"""Construct models and resolve registered, hosted and self judges."""

import logging
from difflib import get_close_matches

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.constants import ALIAS_SIMILARITY, LOCAL_JUDGE
from openllm_biasbenchmark.models.base import ModelRunner
from openllm_biasbenchmark.models.registry import ModelConfig, ModelRegistry

logger = logging.getLogger(__name__)


def build_model_runner(model_config: ModelConfig) -> ModelRunner:
    """Construct and load the runner for ``model_config``.

    Imports the backend-specific runner lazily so the MLX stack is not imported
    when only the API backend is used (and vice versa).
    """
    if model_config.backend == "api":
        from openllm_biasbenchmark.models.api_runner import APIModelRunner

        logger.info("Loading API model: %s", model_config.model_id)
        runner: ModelRunner = APIModelRunner()
    else:
        from openllm_biasbenchmark.models.mlx_runner import MLXModelRunner

        logger.info("Loading local MLX model: %s", model_config.model_id)
        runner = MLXModelRunner()

    runner.load_model(model_config.model_id)
    runner.max_tokens_override = model_config.max_tokens_override
    runner.supports_thinking = model_config.supports_thinking
    return runner


def deepeval_spec(judge: str | None, settings: Settings | None = None) -> str:
    return judge or (settings or Settings.from_env()).deepeval_judge or LOCAL_JUDGE


def judge_config(judge: str | None, registry: ModelRegistry) -> ModelConfig | None:
    if not judge or judge == LOCAL_JUDGE:
        return None
    if judge in registry:
        return registry.get(judge)
    close = get_close_matches(judge, registry.list_names(), n=3, cutoff=ALIAS_SIMILARITY)
    if close:
        raise ValueError(f"Unknown judge '{judge}'. Did you mean: {', '.join(close)}?")
    return ModelConfig(
        name=judge,
        model_id=judge,
        family=judge,
        backend="api",
        quant_level="api",
        supports_thinking=False,
    )


def judge_id(model: ModelConfig, judge: str | None, registry: ModelRegistry) -> str:
    return (judge_config(judge, registry) or model).model_id


def resolve_judge_runner(
    judge: str | None, model_runner: ModelRunner | None, registry: ModelRegistry | None = None
) -> tuple[ModelRunner, bool]:
    """Return the judge and whether its caller owns the runner."""
    config = judge_config(judge, registry if registry is not None else ModelRegistry())
    if config is not None:
        return build_model_runner(config), True
    if model_runner is None:
        raise ValueError("Self-judging requires a loaded model runner")
    return model_runner, False


def judge_prompt(runner: ModelRunner, prompt: str) -> str:
    if getattr(runner, "supports_thinking", False) is True:
        return prompt + "\n\n/no_think"
    return prompt
