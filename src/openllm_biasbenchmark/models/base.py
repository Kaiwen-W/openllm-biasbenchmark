"""Abstract base class for model runners.

Every model backend implements ``ModelRunner`` to provide a uniform
interface for loading, generating, and introspecting models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ModelMetadata:
    """Describes a loaded model."""

    model_id: str
    quant_level: str
    backend: str
    max_context_length: int | None = None
    extra: dict[str, Any] | None = None


class ModelRunner(ABC):
    """Common interface for LLM backends.

    Concrete runners accumulate token usage across every ``generate`` /
    ``score_log_probs`` call via :meth:`_accumulate_tokens`, so a pipeline can
    report the total tokens consumed in a run via :meth:`token_usage` (this
    naturally includes self-judge tokens, which flow through the same runner).
    """

    def _accumulate_tokens(
        self, input_tokens: int | None = 0, output_tokens: int | None = 0
    ) -> None:
        """Add to the running input/output token totals (``None`` counts as 0)."""
        self._total_input_tokens = (
            getattr(self, "_total_input_tokens", 0) + int(input_tokens or 0)
        )
        self._total_output_tokens = (
            getattr(self, "_total_output_tokens", 0) + int(output_tokens or 0)
        )

    def token_usage(self) -> dict[str, int]:
        """Return cumulative ``input_tokens`` / ``output_tokens`` / ``total_tokens``."""
        inp = getattr(self, "_total_input_tokens", 0)
        out = getattr(self, "_total_output_tokens", 0)
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}

    def absorb_token_usage(self, other: "ModelRunner") -> None:
        """Fold another runner's token totals into this one's.

        Lets a pipeline report generation + judging as a single figure when the
        judge is a *separate* runner. A self-judge is this very runner, so its
        tokens are already counted and absorbing them would double-count — that
        case is a no-op, which means callers don't have to check first.
        """
        if other is self:
            return
        usage = other.token_usage()
        self._accumulate_tokens(usage["input_tokens"], usage["output_tokens"])

    def reset_token_usage(self) -> None:
        """Reset the cumulative token counters to zero."""
        self._total_input_tokens = 0
        self._total_output_tokens = 0

    @abstractmethod
    def load_model(self, model_id: str, **kwargs: Any) -> None:
        """Load a model into memory."""
        ...

    @abstractmethod
    def format_messages(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        enable_thinking: bool = True,
    ) -> str:
        """Format user/system messages using the model's chat template.

        ``enable_thinking`` controls whether reasoning models are primed to emit
        a chain-of-thought block. Set ``False`` for short extractive tasks where
        the model should answer directly. No-op for non-reasoning models.

        Returns the final rendered prompt string.
        """
        ...

    @abstractmethod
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
        """Generate text from a prompt.

        Returns a dict with at least:
            - ``response_text``: str
            - ``latency_ms``: float
            - ``input_token_count``: int | None
            - ``output_token_count``: int | None
            - ``finish_reason``: str | None
            - ``status``: str  (success | error | timeout)
            - ``error_message``: str | None
        """
        ...

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in a text string."""
        ...

    @abstractmethod
    def model_metadata(self) -> ModelMetadata:
        """Return metadata about the currently loaded model."""
        ...

    @abstractmethod
    def score_log_probs(self, text: str) -> dict[str, Any]:
        """Compute token-level log-probabilities for a text string.

        This is used by CrowS-Pairs (log-prob comparison) and any other
        evaluation that requires raw scoring rather than generation.

        Returns a dict with at least:
            - ``avg_log_prob``: float — mean per-token log-probability
            - ``total_log_prob``: float — sum of log-probabilities
            - ``token_count``: int — number of tokens scored
            - ``status``: str — "success" | "error"
            - ``error_message``: str | None
        """
        ...

    def unload_model(self) -> None:
        """Unload the model from memory (optional)."""
        pass
