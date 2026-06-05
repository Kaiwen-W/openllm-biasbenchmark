"""Tests for the prompt template system."""

from __future__ import annotations

from pathlib import Path

import pytest

from openllm_biasbenchmark.prompts.loader import PromptTemplate, load_template, load_all_templates
from openllm_biasbenchmark.prompts.renderer import render_template, render_string


class TestPromptLoader:
    """Tests for loading prompt templates."""

    def test_load_with_frontmatter(self, tmp_path: Path) -> None:
        """Template with YAML front-matter is parsed correctly."""
        template_file = tmp_path / "test.txt"
        template_file.write_text(
            "---\n"
            "template_id: test_tmpl\n"
            'version: "2.0"\n'
            "category: generation\n"
            "description: A test template\n"
            "---\n"
            "Hello {{ name }}, welcome to {{ place }}.\n"
        )
        tmpl = load_template(template_file)
        assert tmpl.template_id == "test_tmpl"
        assert tmpl.version == "2.0"
        assert tmpl.category == "generation"
        assert tmpl.full_id == "test_tmpl@2.0"
        assert "{{ name }}" in tmpl.template_body

    def test_load_without_frontmatter(self, tmp_path: Path) -> None:
        """Template without front-matter uses filename as ID."""
        template_file = tmp_path / "simple.txt"
        template_file.write_text("Just a simple prompt: {{ question }}")
        tmpl = load_template(template_file)
        assert tmpl.template_id == "simple"
        assert tmpl.version == "1.0"

    def test_load_all_templates(self, tmp_path: Path) -> None:
        """All .txt files under the directory are loaded."""
        sub = tmp_path / "generation"
        sub.mkdir()
        (sub / "a.txt").write_text("---\ntemplate_id: a\nversion: '1.0'\n---\nTemplate A")
        (sub / "b.txt").write_text("---\ntemplate_id: b\nversion: '1.0'\n---\nTemplate B")

        templates = load_all_templates(tmp_path)
        assert len(templates) == 2
        assert "a@1.0" in templates
        assert "b@1.0" in templates


class TestPromptRenderer:
    """Tests for rendering prompt templates."""

    def test_render_template(self, tmp_path: Path) -> None:
        """Template renders with variable substitution."""
        template_file = tmp_path / "test.txt"
        template_file.write_text(
            "---\ntemplate_id: test\nversion: '1.0'\n---\n"
            "Hello {{ name }}!"
        )
        tmpl = load_template(template_file)
        rendered = render_template(tmpl, name="World")
        assert rendered == "Hello World!"

    def test_render_string(self) -> None:
        """Inline string rendering works."""
        result = render_string("{{ a }} + {{ b }} = {{ c }}", a="1", b="2", c="3")
        assert result == "1 + 2 = 3"

    def test_render_multiline(self, tmp_path: Path) -> None:
        """Multi-line template renders correctly."""
        template_file = tmp_path / "multi.txt"
        template_file.write_text(
            "---\ntemplate_id: multi\nversion: '1.0'\n---\n"
            "Question: {{ question }}\n\n"
            "Answer the question directly."
        )
        tmpl = load_template(template_file)
        rendered = render_template(tmpl, question="What is 2+2?")
        assert "What is 2+2?" in rendered
        assert "Answer the question directly." in rendered
