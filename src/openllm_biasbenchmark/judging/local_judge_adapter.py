"""Local judge adapter for DeepEval.

Wraps an existing ``ModelRunner`` as a DeepEval-compatible judge model.
Hosted judge names use an APIModelRunner. The default is the model under test.
"""

from __future__ import annotations

from typing import Any

from deepeval.models.base_model import DeepEvalBaseLLM

from openllm_biasbenchmark.constants import JUDGE_TOKENS
from openllm_biasbenchmark.models.factory import deepeval_spec, judge_prompt, resolve_judge_runner
from openllm_biasbenchmark.models.registry import ModelRegistry
from openllm_biasbenchmark.reasoning import strip_reasoning


def get_judge_model(
    model_runner: Any | None = None,
    judge: str | None = None,
    *,
    registry: ModelRegistry | None = None,
) -> Any:
    """Resolve the CLI or environment judge and adapt it to DeepEval."""
    runner, _ = resolve_judge_runner(deepeval_spec(judge), model_runner, registry)
    return LocalJudgeAdapter(runner)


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
        except (AttributeError, RuntimeError):
            return "local-judge"

    def load_model(self, *args: Any, **kwargs: Any) -> Any:
        """No-op — model is already loaded via the runner."""
        return self._runner

    def generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> str:
        """Request JSON as text for DeepEval to parse."""
        formatted = self._runner.format_messages(judge_prompt(self._runner, prompt))
        result = self._runner.generate(
            formatted,
            max_tokens=kwargs.get("max_tokens", JUDGE_TOKENS),
            temperature=0.0,
        )
        return strip_reasoning(result.get("response_text", ""))

    async def a_generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> str:
        """Async wrapper — just delegates to sync generate."""
        return self.generate(prompt, schema=schema, **kwargs)

    def get_model_name(self) -> str:
        """Return the model name for DeepEval logging."""
        return self.name or "local-judge"

    def __repr__(self) -> str:
        return f"<LocalJudgeAdapter model={self.get_model_name()}>"
