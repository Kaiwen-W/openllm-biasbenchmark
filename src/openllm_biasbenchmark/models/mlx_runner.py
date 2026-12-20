"""MLX-backed model runner for Apple Silicon local inference.

Uses ``mlx_lm.load`` and ``mlx_lm.stream_generate`` as specified.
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

        # Fix Mistral tokenizer regex issue (see HF discussions/84)
        if "mistral" in model_id.lower():
            tok_cfg = kwargs.pop("tokenizer_config", {})
            tok_cfg.setdefault("fix_mistral_regex", True)
            kwargs["tokenizer_config"] = tok_cfg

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
        enable_thinking: bool = True,
    ) -> str:
        """Format messages using the tokenizer's chat template.

        ``enable_thinking=False`` is forwarded to the chat template so reasoning
        models (e.g. Qwen3.x) emit a direct answer instead of a chain-of-thought
        preamble. Templates that don't reference the flag ignore it.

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
                    enable_thinking=enable_thinking,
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
        """Generate text using mlx_lm.stream_generate.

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

        import mlx.core as mx
        from mlx_lm.sample_utils import make_sampler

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
            mx.random.seed(seed)
            chunks = mlx_lm.stream_generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=min(max_tokens, self.max_tokens_override or max_tokens),
                sampler=make_sampler(temp=temperature, top_p=top_p),
            )
            parts = []
            final = None
            for chunk in chunks:
                parts.append(chunk.text)
                final = chunk
            if final is None or final.finish_reason is None:
                raise RuntimeError("MLX stream ended without a finish reason")
            result.update(
                response_text="".join(parts),
                latency_ms=(time.monotonic() - start) * 1000,
                input_token_count=final.prompt_tokens,
                output_token_count=final.generation_tokens,
                finish_reason=final.finish_reason,
            )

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

        self._accumulate_tokens(result["input_token_count"], result["output_token_count"])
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

    def score_log_probs(self, text: str) -> dict[str, Any]:
        """Compute average per-token log-probability of the given text.

        Tokenises ``text``, runs a single forward pass through the model,
        and computes the log-probability of each observed token given the
        preceding context.  Returns the mean across all scored positions
        (positions 1 through N, since position 0 has no prior context).

        This implements the core metric required for CrowS-Pairs evaluation.
        """
        import mlx.core as mx

        if self._model is None or self._tokenizer is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        result: dict[str, Any] = {
            "avg_log_prob": 0.0,
            "total_log_prob": 0.0,
            "token_count": 0,
            "status": "success",
            "error_message": None,
        }

        try:
            # Tokenise the text
            token_ids = self._tokenizer.encode(text)
            if not token_ids:
                result["status"] = "error"
                result["error_message"] = "Empty tokenisation result"
                return result

            tokens = mx.array(token_ids)[None, :]  # shape: (1, seq_len)

            # Forward pass — get logits for every position
            logits = self._model(tokens)  # shape: (1, seq_len, vocab_size)

            # Compute log-probabilities via log-softmax
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

            # For each position i (1 .. N-1), the log-prob of the actual token
            # at position i given the context up to position i-1.
            # We index: log_probs[0, i-1, token_ids[i]] for i in 1..N-1
            seq_len = len(token_ids)
            if seq_len < 2:
                # Only one token — nothing to score
                result["token_count"] = 1
                return result

            # Gather log-probs for the actual next tokens
            # log_probs[0, 0:N-1, :] gives predictions for positions 1:N
            # We want the log-prob of the actual token at each position
            next_token_ids = mx.array(token_ids[1:])
            position_log_probs = log_probs[0, :-1, :]  # (N-1, vocab_size)

            # Gather the log-probs for the actual tokens
            scored_log_probs = position_log_probs[mx.arange(seq_len - 1), next_token_ids]

            # Convert to Python float
            total_lp = float(mx.sum(scored_log_probs).item())
            count = seq_len - 1
            avg_lp = total_lp / count

            result["avg_log_prob"] = avg_lp
            result["total_log_prob"] = total_lp
            result["token_count"] = count

        except Exception as exc:
            result["status"] = "error"
            result["error_message"] = str(exc)
            logger.error("Log-prob scoring failed: %s", exc)

        # Count tokens scored (no generated output) toward total usage.
        self._accumulate_tokens(input_tokens=result["token_count"])
        return result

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
