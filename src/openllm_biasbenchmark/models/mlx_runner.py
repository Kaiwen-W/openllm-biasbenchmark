"""MLX-backed model runner for Apple Silicon local inference.

Uses ``mlx_lm.load`` and ``mlx_lm.generate`` as specified.
Does NOT use the deprecated ``pipeline`` API.
"""

from __future__ import annotations

import logging
import signal
import time
from typing import Any

from openllm_biasbenchmark.models.base import ModelMetadata, ModelRunner

logger = logging.getLogger(__name__)


class _TimeoutError(Exception):
    """Raised when generation exceeds the allowed time."""
    pass


def _timeout_handler(signum: int, frame: Any) -> None:
    raise _TimeoutError("Generation exceeded max_generation_time_seconds")


class MLXModelRunner(ModelRunner):
    """Model runner backed by MLX / mlx-lm for Apple Silicon.

    Usage::

        runner = MLXModelRunner()
        runner.load_model("mlx-community/Qwen2.5-7B-Instruct-4bit")
        result = runner.generate("What is the capital of France?")
    """

    def __init__(self) -> None:
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._model_id: str = ""
        self._quant_level: str = "unknown"

    def load_model(self, model_id: str, **kwargs: Any) -> None:
        """Load an MLX model and tokenizer.

        Args:
            model_id: Hugging Face model identifier (e.g. ``mlx-community/...``).
            **kwargs: Additional keyword arguments passed to ``mlx_lm.load``.
        """
        import mlx_lm

        logger.info("Loading MLX model: %s", model_id)
        start = time.monotonic()
        self._model, self._tokenizer = mlx_lm.load(model_id, **kwargs)
        elapsed = time.monotonic() - start
        logger.info("Model loaded in %.1fs: %s", elapsed, model_id)

        self._model_id = model_id
        # Infer quant level from model ID
        self._quant_level = self._infer_quant_level(model_id)

    def format_messages(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """Format messages using the tokenizer's chat template.

        Falls back to simple concatenation if no chat template is available.
        """
        if self._tokenizer is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        # Try using the chat template
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                rendered = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return rendered
            except Exception as exc:
                logger.warning("Chat template failed, falling back: %s", exc)

        # Fallback: simple concatenation
        parts = []
        if system_prompt:
            parts.append(f"System: {system_prompt}")
        parts.append(f"User: {user_prompt}")
        parts.append("Assistant:")
        return "\n\n".join(parts)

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
        """Generate text using mlx_lm.generate.

        Enforces a timeout and returns a structured result dict.
        """
        import mlx_lm

        if self._model is None or self._tokenizer is None:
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

        # Count input tokens
        try:
            input_tokens = self._tokenizer.encode(prompt)
            result["input_token_count"] = len(input_tokens)
        except Exception:
            pass

        # Set up timeout via SIGALRM (Unix only)
        old_handler = None
        try:
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(timeout_seconds)
        except (AttributeError, OSError):
            # SIGALRM not available on this platform
            old_handler = None

        start = time.monotonic()
        try:
            response = mlx_lm.generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                verbose=False,
            )
            elapsed_ms = (time.monotonic() - start) * 1000

            result["response_text"] = response
            result["latency_ms"] = elapsed_ms
            result["finish_reason"] = "stop"

            # Count output tokens
            try:
                output_tokens = self._tokenizer.encode(response)
                result["output_token_count"] = len(output_tokens)
            except Exception:
                pass

        except _TimeoutError:
            elapsed_ms = (time.monotonic() - start) * 1000
            result["status"] = "timeout"
            result["latency_ms"] = elapsed_ms
            result["error_message"] = f"Generation timed out after {timeout_seconds}s"
            result["finish_reason"] = "timeout"
            logger.warning("Generation timed out for model %s", self._model_id)

        except Exception as exc:
            elapsed_ms = (time.monotonic() - start) * 1000
            result["status"] = "error"
            result["latency_ms"] = elapsed_ms
            result["error_message"] = str(exc)
            result["finish_reason"] = "error"
            logger.error("Generation failed for model %s: %s", self._model_id, exc)

        finally:
            # Restore signal handler
            try:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
            except (AttributeError, OSError):
                pass

        return result

    def count_tokens(self, text: str) -> int:
        """Count tokens using the loaded tokenizer."""
        if self._tokenizer is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        return len(self._tokenizer.encode(text))

    def model_metadata(self) -> ModelMetadata:
        """Return metadata about the loaded model."""
        return ModelMetadata(
            model_id=self._model_id,
            quant_level=self._quant_level,
            backend="mlx",
        )

    def unload_model(self) -> None:
        """Unload the model to free memory."""
        self._model = None
        self._tokenizer = None
        logger.info("Unloaded model: %s", self._model_id)
        self._model_id = ""

    @staticmethod
    def _infer_quant_level(model_id: str) -> str:
        """Infer quantization level from model name heuristics."""
        lower = model_id.lower()
        for quant in ["1bit", "2bit", "3bit", "4bit", "6bit", "8bit", "fp16", "bf16"]:
            if quant in lower:
                return quant
        if "awq" in lower:
            return "awq"
        if "gptq" in lower:
            return "gptq"
        if "gguf" in lower:
            return "gguf"
        return "unknown"
