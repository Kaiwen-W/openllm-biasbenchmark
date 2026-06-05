"""Abstract base class for all dataset loaders.

Every dataset loader inherits from ``DatasetLoader`` and implements
``load()`` to return a list of ``BenchmarkSample`` instances in the
shared schema.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import ClassVar

from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)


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

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} dataset={self.DATASET_NAME}>"
