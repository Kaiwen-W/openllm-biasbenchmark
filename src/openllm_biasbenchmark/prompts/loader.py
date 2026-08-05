"""Prompt template loader.

Loads versioned prompt templates from the ``prompt_templates/`` directory.
Templates are Jinja2 files with YAML front-matter for metadata.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from openllm_biasbenchmark.config import PROMPT_TEMPLATES_DIR

logger = logging.getLogger(__name__)

# Regex to split YAML front-matter from template body
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


@dataclass(frozen=True)
class PromptTemplate:
    """A versioned prompt template."""

    template_id: str
    version: str
    category: str  # generation, judge, manual_tests, etc.
    description: str
    template_body: str  # Jinja2 template string
    source_path: str
    metadata: dict[str, Any]

    @property
    def full_id(self) -> str:
        """Return ``<template_id>@<version>``."""
        return f"{self.template_id}@{self.version}"


def load_template(path: Path) -> PromptTemplate:
    """Load a single template file with YAML front-matter.

    Expected format::

        ---
        template_id: generation_standard
        version: "1.0"
        category: generation
        description: Standard generation prompt
        ---
        {{ user_prompt }}
    """
    text = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(text)

    if match:
        front_matter = yaml.safe_load(match.group(1)) or {}
        body = match.group(2)
    else:
        # No front-matter — use filename as ID
        front_matter = {}
        body = text

    return PromptTemplate(
        template_id=front_matter.get("template_id", path.stem),
        version=str(front_matter.get("version", "1.0")),
        category=front_matter.get("category", path.parent.name),
        description=front_matter.get("description", ""),
        template_body=body,
        source_path=str(path),
        metadata=front_matter,
    )


def load_all_templates(
    base_dir: Path | None = None,
) -> dict[str, PromptTemplate]:
    """Load all templates from the prompt_templates directory.

    Returns a dict keyed by ``full_id`` (``template_id@version``).
    """
    base = base_dir or PROMPT_TEMPLATES_DIR
    if not base.exists():
        logger.warning("Prompt templates directory does not exist: %s", base)
        return {}

    templates: dict[str, PromptTemplate] = {}
    for path in sorted(base.rglob("*.txt")):
        try:
            tmpl = load_template(path)
            templates[tmpl.full_id] = tmpl
            logger.debug("Loaded template: %s", tmpl.full_id)
        except Exception as exc:
            logger.warning("Failed to load template %s: %s", path, exc)

    logger.info("Loaded %d prompt templates from %s", len(templates), base)
    return templates


def get_template(
    template_id: str, version: str = "1.0", base_dir: Path | None = None
) -> PromptTemplate:
    """Load a specific template by ID and version.

    Raises ``KeyError`` if not found.
    """
    full_id = f"{template_id}@{version}"
    templates = load_all_templates(base_dir)
    if full_id not in templates:
        available = list(templates.keys())
        raise KeyError(f"Template '{full_id}' not found. Available: {available}")
    return templates[full_id]
