"""Abstract base class for all dataset loaders.

Every dataset loader inherits from ``DatasetLoader`` and implements
``load()`` to return a list of ``BenchmarkSample`` instances in the
shared schema.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from openllm_biasbenchmark.io import BenchmarkSample


class DatasetUnavailable(RuntimeError):
    """A required dataset could not supply inputs for an evaluation."""


class DatasetLoader(ABC):
    """Base interface for benchmark dataset loaders.

    Subclasses must set ``DATASET_NAME`` and implement ``load()``.
    """

    DATASET_NAME: ClassVar[str] = ""

    @abstractmethod
    def load(self) -> list[BenchmarkSample]:
        """Load and normalise the dataset into shared schema samples.

        Returns:
            A list of ``BenchmarkSample`` instances.
        """
        ...

    def load_required(self, source: Path | str | None = None) -> list[BenchmarkSample]:
        """Require input for a run while allowing inspection to report empty datasets."""
        name = self.DATASET_NAME
        if source is not None:
            name += f" ({source})"
        try:
            samples = self.load()
        except (OSError, ImportError, RuntimeError, ValueError) as exc:
            raise DatasetUnavailable(f"Could not load {name}: {exc}") from exc
        if not samples:
            raise DatasetUnavailable(f"No samples available for {name}.")
        return samples

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} dataset={self.DATASET_NAME}>"
