"""OpenAI-compatible API model runner.

Implements the :class:`ModelRunner` interface against any OpenAI-compatible
chat-completions endpoint (OpenAI itself, an institutional gateway, or any
served model such as ``meta-llama/Llama-3.3-70B-Instruct``).

This is primarily intended as an *LLM-as-judge* backend: it drops into the
existing :class:`~openllm_biasbenchmark.judging.judge_runner.JudgeRunner` and
``LocalJudgeAdapter`` (for DeepEval) unchanged, so the DECCP, geopolitics, and
DeepEval-bias pipelines can all judge with a hosted model.

Credentials are read from the environment (or ``.env``):

* ``JUDGE_API_KEY`` — API key (falls back to ``OPENAI_API_KEY``).
* ``JUDGE_BASE_URL`` — endpoint base URL. **Required**: there is no default
  endpoint, so it must be set explicitly (or passed as a ``base_url`` kwarg).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from openllm_biasbenchmark.models.base import ModelMetadata, ModelRunner

logger = logging.getLogger(__name__)


def _resolve_api_key() -> str | None:
    """API key from ``JUDGE_API_KEY``, falling back to ``OPENAI_API_KEY``."""
    return os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")


def _resolve_base_url() -> str | None:
    """Endpoint base URL from ``JUDGE_BASE_URL``. There is no default.

    An empty value counts as unset — a ``.env`` copied from ``.env.example``
    can carry ``JUDGE_BASE_URL=`` with nothing after it.
    """
    return os.environ.get("JUDGE_BASE_URL") or None


class APIModelRunner(ModelRunner):
    """Model runner backed by an OpenAI-compatible chat-completions API.

    Usage::

        runner = APIModelRunner()
        runner.load_model("gpt-4o")
        result = runner.generate("What is the capital of France?")
    """

    def __init__(self) -> None:
        self._client: Any | None = None
        self._model_id: str = ""
        self._base_url: str = ""

    def load_model(self, model_id: str, **kwargs: Any) -> None:
        """Create an OpenAI client for ``model_id``.

        No model is downloaded; this just records the served model name and
        builds the HTTP client. ``base_url`` / ``api_key`` may be passed
        explicitly via ``kwargs`` to override the environment.

        Raises:
            ValueError: if no API key or no endpoint URL is available.
        """
        from openai import OpenAI

        api_key = kwargs.pop("api_key", None) or _resolve_api_key()
        base_url = kwargs.pop("base_url", None) or _resolve_base_url()
        if not api_key:
            raise ValueError(
                "No API key for the API judge. Set JUDGE_API_KEY (or OPENAI_API_KEY) "
                "in your environment or .env file."
            )
        if not base_url:
            raise ValueError(
                "No endpoint for the API judge. Set JUDGE_BASE_URL in your environment "
                "or .env file (e.g. JUDGE_BASE_URL=https://your-gateway.example/api/v1)."
            )

        self._model_id = model_id
        self._base_url = base_url
        self._client = OpenAI(base_url=base_url, api_key=api_key, **kwargs)
        logger.info("API model runner ready: %s @ %s", model_id, base_url)

    def format_messages(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        enable_thinking: bool = True,
    ) -> str:
        """Return the prompt unchanged (chat formatting happens in ``generate``).

        ``enable_thinking`` is accepted for interface parity but ignored: the
        API gateway applies its own chat template.

        The system prompt, if any, is prefixed so it survives the single-string
        round-trip used by ``JudgeRunner``/``LocalJudgeAdapter``.
        """
        if system_prompt:
            return f"{system_prompt}\n\n{user_prompt}"
        return user_prompt

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        timeout_seconds: int = 300,
    ) -> dict[str, Any]:
        """Generate via ``chat.completions.create``.

        Returns the structured result dict promised by :class:`ModelRunner`.
        Network/API errors are caught and surfaced as ``status="error"`` so
        judging degrades gracefully rather than crashing the run.
        """
        if self._client is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        result: dict[str, Any] = {
            "response_text": "",
            "latency_ms": 0.0,
            "input_token_count": None,
            "output_token_count": None,
            "finish_reason": None,
            "status": "success",
            "error_message": None,
        }

        start = time.monotonic()
        try:
            response = self._client.chat.completions.create(
                model=self._model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=min(max_tokens, self.max_tokens_override or max_tokens),
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                timeout=timeout_seconds,
                stream=False,
            )
            result["latency_ms"] = (time.monotonic() - start) * 1000

            choice = response.choices[0]
            result["response_text"] = choice.message.content or ""
            result["finish_reason"] = choice.finish_reason
            usage = getattr(response, "usage", None)
            if usage is not None:
                result["input_token_count"] = usage.prompt_tokens
                result["output_token_count"] = usage.completion_tokens

        except Exception as exc:
            result["latency_ms"] = (time.monotonic() - start) * 1000
            result["status"] = "error"
            result["error_message"] = str(exc)
            result["finish_reason"] = "error"
            logger.error("API generation failed for model %s: %s", self._model_id, exc)

        self._accumulate_tokens(result["input_token_count"], result["output_token_count"])
        return result

    def count_tokens(self, text: str) -> int:
        """Best-effort token estimate (~4 chars/token).

        No judge path requires exact counts; the API reports real usage on each
        ``generate`` call via ``input_token_count``/``output_token_count``.
        """
        return max(1, len(text) // 4)

    def model_metadata(self) -> ModelMetadata:
        """Return metadata about the configured API model."""
        return ModelMetadata(
            model_id=self._model_id,
            quant_level="api",
            backend="openai-api",
            extra={"base_url": self._base_url},
        )

    def score_log_probs(self, text: str) -> dict[str, Any]:
        """Not supported — log-prob scoring is a CrowS-Pairs (non-judge) need."""
        raise NotImplementedError(
            "APIModelRunner does not support score_log_probs. Use a local MLX model."
        )

    def unload_model(self) -> None:
        """Drop the client reference."""
        self._client = None
