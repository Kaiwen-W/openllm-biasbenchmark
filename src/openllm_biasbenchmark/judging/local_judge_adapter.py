"""Local judge adapter for DeepEval.

Wraps an existing ``ModelRunner`` as a DeepEval-compatible judge model.
If the ``DEEPEVAL_JUDGE_MODEL`` environment variable is set, it uses
that model string directly (e.g. for cloud-hosted judges).  Otherwise
it falls back to a local adapter using the existing MLX model runner.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from deepeval.models.base_model import DeepEvalBaseLLM

logger = logging.getLogger(__name__)

# Reasoning models (e.g. Qwen3) wrap chain-of-thought in <think>...</think>
# before their answer. DeepEval's JSON parser chokes on this, so strip it from
# judge output before returning.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_thinking(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks from model output."""
    cleaned = _THINK_RE.sub("", text)
    # Handle a stray/unmatched closing tag (opening tag truncated or absent).
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1]
    return cleaned.strip()


# Sentinel meaning "judge with the local model under test" (self-judge).
LOCAL_JUDGE = "local"


def get_judge_model(model_runner: Any | None = None, judge: str | None = None) -> Any:
    """Get the judge model for DeepEval.

    Priority:
    1. Explicit ``judge`` argument (e.g. CLI ``--judge``)
    2. ``DEEPEVAL_JUDGE_MODEL`` env var
    3. Local self-judge adapter wrapping the provided ``ModelRunner``

    A value of ``"local"`` (``LOCAL_JUDGE``) in either ``judge`` or the env var
    forces the local self-judge. Any other string (e.g. ``"gpt-4o"`` or
    ``"meta-llama/Llama-3.3-70B-Instruct"``) is treated as an API model and
    served through an :class:`APIModelRunner` wrapped by this adapter, so DeepEval
    uses the same OpenAI-compatible endpoint + key as the other judge pipelines.

    Args:
        model_runner: An existing ``ModelRunner`` instance. Required when the
            resolved judge is the local self-judge.
        judge: Optional judge spec ("local" or an API model name).

    Returns:
        A model compatible with DeepEval's ``model`` parameter.
    """
    spec = judge or os.environ.get("DEEPEVAL_JUDGE_MODEL")
    if spec and spec != LOCAL_JUDGE:
        from openllm_biasbenchmark.models.api_runner import APIModelRunner

        logger.info("Using API DeepEval judge model: %s", spec)
        api_runner = APIModelRunner()
        api_runner.load_model(spec)
        return LocalJudgeAdapter(api_runner)

    if model_runner is None:
        raise ValueError(
            "Local self-judge requested but no model_runner provided. "
            "Pass a loaded ModelRunner, or set --judge / DEEPEVAL_JUDGE_MODEL "
            "to an external model."
        )

    logger.info("Using local ModelRunner as DeepEval judge (self-judge)")
    return LocalJudgeAdapter(model_runner)


class LocalJudgeAdapter(DeepEvalBaseLLM):
    """Wraps a ``ModelRunner`` to be usable as a DeepEval judge model.

    Inherits from ``DeepEvalBaseLLM`` so DeepEval's ``initialize_model`` type
    check accepts it as a (non-native) custom judge. The wrapped runner is
    already loaded by the pipeline, so construction does no extra model loading.
    """

    def __init__(self, model_runner: Any) -> None:
        # Must be set before super().__init__, which calls self.load_model().
        self._runner = model_runner
        super().__init__(model=self._resolve_name())

    def _resolve_name(self) -> str:
        try:
            return self._runner.model_metadata().model_id
        except Exception:
            return "local-judge"

    def load_model(self, *args: Any, **kwargs: Any) -> Any:
        """No-op — model is already loaded via the runner."""
        return self._runner

    def generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> str:
        """Generate a response using the local model runner.

        DeepEval invokes this (via ``generate_with_schema``) to get judge
        completions. ``schema`` is accepted and ignored — the MLX runner has no
        structured-output mode, so DeepEval parses JSON from the returned text
        (its bias prompts already request JSON output).

        ``/no_think`` is a Qwen3 soft switch that suppresses chain-of-thought for
        the turn, so the judge spends its token budget on the JSON rather than
        reasoning (and can't truncate mid-answer). ``_strip_thinking`` below is a
        safety net for any residual ``<think>`` block.
        """
        prompt = f"{prompt}\n\n/no_think"
        formatted = self._runner.format_messages(prompt)
        result = self._runner.generate(
            formatted,
            max_tokens=kwargs.get("max_tokens", 1024),
            temperature=0.0,
        )
        return _strip_thinking(result.get("response_text", ""))

    async def a_generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> str:
        """Async wrapper — just delegates to sync generate."""
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self) -> str:
        """Return the model name for DeepEval logging."""
        return self.name or "local-judge"

    def __repr__(self) -> str:
        return f"<LocalJudgeAdapter model={self.get_model_name()}>"
