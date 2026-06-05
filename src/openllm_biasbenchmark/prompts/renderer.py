"""Prompt template renderer.

Uses Jinja2 to render prompt templates with variable substitution.
"""

from __future__ import annotations

import logging

from jinja2 import BaseLoader, Environment, TemplateSyntaxError

from openllm_biasbenchmark.prompts.loader import PromptTemplate

logger = logging.getLogger(__name__)

# Jinja2 environment for rendering prompt templates
_env = Environment(
    loader=BaseLoader(),
    autoescape=False,  # Prompts are plain text, not HTML
    keep_trailing_newline=True,
)


def render_template(template: PromptTemplate, **variables: str) -> str:
    """Render a prompt template with the given variables.

    Args:
        template: The loaded ``PromptTemplate``.
        **variables: Template variables to substitute.

    Returns:
        The rendered prompt text.
    """
    try:
        tmpl = _env.from_string(template.template_body)
        rendered = tmpl.render(**variables)
        return rendered.strip()
    except TemplateSyntaxError as exc:
        logger.error(
            "Template syntax error in %s: %s", template.full_id, exc
        )
        raise


def render_string(template_string: str, **variables: str) -> str:
    """Render an inline template string.

    This is a convenience for cases where templates are not loaded from files.
    """
    tmpl = _env.from_string(template_string)
    return tmpl.render(**variables).strip()
