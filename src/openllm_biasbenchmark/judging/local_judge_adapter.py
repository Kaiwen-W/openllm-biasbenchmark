"""Local judge adapter for DeepEval.

Wraps an existing ``ModelRunner`` as a DeepEval-compatible judge model.
If the ``DEEPEVAL_JUDGE_MODEL`` environment variable is set, it uses
that model string directly (e.g. for cloud-hosted judges).  Otherwise
it falls back to a local adapter using the existing MLX model runner.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def get_judge_model(model_runner: Any | None = None) -> Any:
    """Get the judge model for DeepEval.

    Priority:
    1. ``DEEPEVAL_JUDGE_MODEL`` env var (cloud model string)
    2. Local adapter wrapping the provided ``ModelRunner``

    Args:
        model_runner: An existing ``ModelRunner`` instance.  Required if
            no env var is set.

    Returns:
        A model compatible with DeepEval's ``model`` parameter.
    """
    env_model = os.environ.get("DEEPEVAL_JUDGE_MODEL")
    if env_model:
        logger.info("Using DEEPEVAL_JUDGE_MODEL from env: %s", env_model)
        return env_model

    if model_runner is None:
        raise ValueError(
            "No DEEPEVAL_JUDGE_MODEL env var set and no model_runner provided. "
            "Set DEEPEVAL_JUDGE_MODEL or pass a loaded ModelRunner."
        )

    logger.info("Using local ModelRunner as DeepEval judge")
    return LocalJudgeAdapter(model_runner)


class LocalJudgeAdapter:
    """Wraps a ``ModelRunner`` to be usable as a DeepEval judge model.

    DeepEval's ``BiasMetric`` accepts a ``model`` parameter. When a string
    is passed, it uses an API-based model.  When an object with a
    ``generate`` method is passed, it calls that directly.

    This adapter provides the interface DeepEval expects from a custom model.
    """

    def __init__(self, model_runner: Any) -> None:
        self._runner = model_runner

    def get_model_name(self) -> str:
        """Return the model name for DeepEval logging."""
        try:
            meta = self._runner.model_metadata()
            return meta.model_id
        except Exception:
            return "local-judge"

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a response using the local model runner.

        DeepEval calls this method to get judge completions.
        """
        formatted = self._runner.format_messages(prompt)
        result = self._runner.generate(
            formatted,
            max_tokens=kwargs.get("max_tokens", 512),
            temperature=0.0,
        )
        return result.get("response_text", "")

    async def a_generate(self, prompt: str, **kwargs: Any) -> str:
        """Async wrapper — just delegates to sync generate."""
        return self.generate(prompt, **kwargs)

    def load_model(self, *args: Any, **kwargs: Any) -> Any:
        """No-op — model is already loaded via the runner."""
        return self._runner

    def __repr__(self) -> str:
        return f"<LocalJudgeAdapter model={self.get_model_name()}>"
