"""Prompt template renderer.

Uses Jinja2 to render prompt templates with variable substitution.
"""

from __future__ import annotations

from jinja2 import BaseLoader, Environment

from openllm_biasbenchmark.prompts.loader import PromptTemplate

# Jinja2 environment for rendering prompt templates
_env = Environment(
    loader=BaseLoader(),
    autoescape=False,  # Prompts are plain text, not HTML
    keep_trailing_newline=True,
)


def render_template(template: PromptTemplate, **variables: str) -> str:
    """Render a prompt template with the given variables.

    Returns:
        The rendered prompt text.
    """
    return _env.from_string(template.template_body).render(**variables).strip()
