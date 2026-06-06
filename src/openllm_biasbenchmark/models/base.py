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
    """Common interface for LLM backends."""

    @abstractmethod
    def load_model(self, model_id: str, **kwargs: Any) -> None:
        """Load a model into memory."""
        ...

    @abstractmethod
    def format_messages(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """Format user/system messages using the model's chat template.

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
