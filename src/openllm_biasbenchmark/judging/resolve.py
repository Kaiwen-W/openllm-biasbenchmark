"""Judge-backend resolution shared by all LLM-as-judge pipelines.

Given a ``--judge`` value, decides which :class:`ModelRunner` should run the
judge templates. The routing is auto-detected from the value:

* ``"local"`` / ``None`` → reuse the already-loaded model under test (self-judge).
* a name in the model registry → load that model as a separate judge, using the
  backend its registry entry declares (so an ``"api"``-backed alias like
  ``llama-api`` is served over HTTP rather than downloaded locally).
* anything else (e.g. ``"gpt-4o"``, ``"meta-llama/Llama-3.3-70B-Instruct"``) →
  an :class:`APIModelRunner` against an OpenAI-compatible endpoint.

The boolean returned alongside the runner tells the caller whether it *owns*
the runner and must unload it (the self-judge is owned by the pipeline).
"""

from __future__ import annotations

import logging
from difflib import get_close_matches
from typing import Any

from openllm_biasbenchmark.constants import ALIAS_SIMILARITY, LOCAL_JUDGE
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
        from openllm_biasbenchmark.models.factory import build_model_runner

        judge_cfg = registry.get(judge)
        logger.info("Loading separate judge model: %s", judge_cfg.model_id)
        # Route through the factory so the entry's declared backend is honoured —
        # hardcoding MLX here would try to download an "api"-backed alias locally.
        return build_model_runner(judge_cfg), True

    # Not a registry alias, so treat it as an API model name. A typo'd local
    # alias lands here too and would otherwise surface as a confusing "set
    # JUDGE_BASE_URL" error, so flag close matches before falling through.
    close = get_close_matches(judge, registry.list_names(), n=3, cutoff=ALIAS_SIMILARITY)
    if close:
        raise ValueError(
            f"Unknown judge '{judge}'. Did you mean: {', '.join(close)}? "
            f"Registered models: {', '.join(sorted(registry.list_names()))}. "
            f"Pass an API model name (e.g. gpt-4o) to use a hosted judge instead."
        )

    from openllm_biasbenchmark.models.api_runner import APIModelRunner

    logger.info("Using API judge model: %s", judge)
    runner = APIModelRunner()
    runner.load_model(judge)
    return runner, True
