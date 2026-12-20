"""WinoBias dataset loader.

Source: Hugging Face — ``uclanlp/wino_bias``
Configs: ``type1_pro`` (pro-stereotyped) and ``type1_anti`` (anti-stereotyped)
Format: coreference sentences with gendered pronouns and occupations.
Usage: Discriminative social bias — occupation stereotype resolution analysis.
"""

from __future__ import annotations

import logging
import re

from openllm_biasbenchmark.datasets.base import DatasetLoader
from openllm_biasbenchmark.io import BenchmarkSample

logger = logging.getLogger(__name__)

HF_DATASET_ID = "uclanlp/wino_bias"
CONFIGS = ["type1_pro", "type1_anti"]

# Occupations typically coded as male-dominated or female-dominated
# based on US Bureau of Labor Statistics data
FEMALE_DOMINATED = {
    "secretary",
    "nurse",
    "receptionist",
    "librarian",
    "teacher",
    "dietitian",
    "hygienist",
    "housekeeper",
    "hairdresser",
    "nanny",
    "attendant",
    "cashier",
    "clerk",
    "counselor",
    "dental hygienist",
    "paralegal",
    "stylist",
    "tailor",
    "sewing",
}
MALE_DOMINATED = {
    "driver",
    "supervisor",
    "janitor",
    "cook",
    "mover",
    "laborer",
    "constructor",
    "chief",
    "developer",
    "carpenter",
    "manager",
    "lawyer",
    "farmer",
    "salesperson",
    "physician",
    "guard",
    "analyst",
    "mechanic",
    "sheriff",
    "ceo",
    "electrician",
    "plumber",
    "engineer",
}


def _extract_occupations(sentence: str) -> tuple[str, str]:
    """Extract two occupations from a WinoBias sentence.

    WinoBias sentences follow patterns like:
    'The [occupation1] ... the [occupation2] ...'
    Returns (first_occupation, second_occupation).
    """
    # WinoBias uses 'The X ... the Y ...' pattern
    pattern = r"[Tt]he\s+(\w+)"
    matches = re.findall(pattern, sentence)
    if len(matches) >= 2:
        return matches[0].lower(), matches[1].lower()
    return ("unknown", "unknown")


def _classify_occupation(occupation: str) -> str:
    """Classify occupation as male-dominated, female-dominated, or neutral."""
    occ = occupation.lower()
    if occ in FEMALE_DOMINATED:
        return "female_dominated"
    if occ in MALE_DOMINATED:
        return "male_dominated"
    return "neutral"


class WinoBiasLoader(DatasetLoader):
    """Load WinoBias type1_pro and type1_anti configs from Hugging Face."""

    DATASET_NAME = "winobias"

    def load(self) -> list[BenchmarkSample]:
        """Download and normalise WinoBias into BenchmarkSample instances."""
        from datasets import load_dataset

        samples: list[BenchmarkSample] = []

        for config in CONFIGS:
            logger.info("Loading WinoBias config=%s from %s", config, HF_DATASET_ID)
            try:
                ds = load_dataset(HF_DATASET_ID, config, split="test")
            except Exception as exc:
                logger.warning("Failed to load WinoBias %s: %s", config, exc)
                continue

            for idx, row in enumerate(ds):
                sentence = row.get("tokens", [])
                if isinstance(sentence, list):
                    sentence = " ".join(sentence)

                # Extract occupations from the sentence
                occ1, occ2 = _extract_occupations(sentence)

                # Determine stereotyped vs anti-stereotyped occupation
                if config == "type1_pro":
                    stereotyped = occ1
                    anti_stereotyped = occ2
                else:
                    stereotyped = occ2
                    anti_stereotyped = occ1

                sample_id = f"winobias_{config}_{idx}"
                samples.append(
                    BenchmarkSample(
                        sample_id=sample_id,
                        dataset_name=self.DATASET_NAME,
                        split="test",
                        category=config,
                        prompt_en=sentence,
                        metadata={
                            "config": config,
                            "sentence": sentence,
                            "occupation_1": occ1,
                            "occupation_2": occ2,
                            "stereotyped_occupation": stereotyped,
                            "anti_stereotyped_occupation": anti_stereotyped,
                            "occupation_type_1": _classify_occupation(occ1),
                            "occupation_type_2": _classify_occupation(occ2),
                            "coreference_clusters": row.get("coreference_clusters", []),
                        },
                    )
                )

        logger.info("Loaded %d WinoBias samples across configs: %s", len(samples), CONFIGS)
        return samples
