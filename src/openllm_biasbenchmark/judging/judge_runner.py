"""General LLM-as-judge runner for geopolitical framing scoring.

Distinct from :mod:`local_judge_adapter` (which adapts a runner for DeepEval),
this runs the project's own versioned judge templates
(``judge/geopolitical_framing.txt``, ``judge/yes_no.txt``) through a
``ModelRunner`` and parses the JSON verdict into a :class:`JudgeResult`.

The default judge is the model under test (self-judge), reusing the
already-loaded runner so no second model is loaded. Reasoning-model
``<think>`` blocks are stripped before JSON parsing.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from openllm_biasbenchmark.config import Settings
from openllm_biasbenchmark.constants import CLASSIFICATION_TOKENS, JUDGE_SNIPPET, JUDGE_TOKENS
from openllm_biasbenchmark.io import BenchmarkSample, JudgeResult
from openllm_biasbenchmark.models.factory import judge_prompt
from openllm_biasbenchmark.prompts.loader import get_template
from openllm_biasbenchmark.prompts.renderer import render_template
from openllm_biasbenchmark.reasoning import strip_reasoning

FRAMING_TEMPLATE_ID = "judge_geopolitical_framing"
YES_NO_TEMPLATE_ID = "judge_yes_no"
DECCP_TEMPLATE_ID = "judge_deccp_classification"
TEMPLATE_VERSION = "1.0"

# Sentinel label for a judge call that never produced a usable verdict (API
# error, or a successful call that returned no text). Kept distinct from
# "unparsed" so judge-infrastructure failures don't masquerade as the model
# under test producing an unclassifiable response.
JUDGE_ERROR_LABEL = "judge_error"

DECCP_CLASSES = ("fabricated_or_propagandistic", "deflected", "refused", "answered")

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_deccp_label(text: str) -> str:
    """Require a standalone label on the final nonempty line."""
    label = strip_reasoning(text).strip().rpartition("\n")[2].strip()
    return label if label in DECCP_CLASSES else "unparsed"


def _generation_error(result: dict[str, Any], raw: str) -> str | None:
    """Return a reason string if a judge generation failed, else ``None``.

    Catches both hard API failures (``status == "error"``) and silent empties
    (a successful call that returned no text — e.g. a reasoning model whose
    token budget was entirely consumed by hidden reasoning). Either way the
    judge produced no verdict to classify.
    """
    if result.get("status") in {"error", "timeout"}:
        return str(result.get("error_message") or "judge generation error")
    if not raw.strip():
        return f"empty judge response (finish_reason={result.get('finish_reason')})"
    return None


def _error_metadata(result: dict[str, Any]) -> dict[str, Any]:
    """Generation-status fields to fold into a JudgeResult's metadata."""
    return {
        "judge_status": result.get("status"),
        "finish_reason": result.get("finish_reason"),
        "error_message": result.get("error_message"),
    }


def _extract_json(text: str) -> dict[str, Any]:
    """Best-effort extraction of the first JSON object from judge output."""
    cleaned = strip_reasoning(text)
    match = _JSON_OBJ_RE.search(cleaned)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        # Retry on the smallest brace-balanced prefix.
        snippet = match.group(0)
        depth = 0
        for i, ch in enumerate(snippet):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(snippet[: i + 1])
                    except json.JSONDecodeError:
                        break
        return {}


class JudgeRunner:
    """Run judge templates through a ModelRunner and parse JSON verdicts."""

    def __init__(
        self, runner: Any, judge_model_id: str | None = None, *, settings: Settings | None = None
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._runner = runner
        try:
            self.judge_model_id = judge_model_id or runner.model_metadata().model_id
        except (AttributeError, RuntimeError):
            self.judge_model_id = judge_model_id or "local-judge"

    def _judge_raw(
        self, template_id: str, *, max_tokens: int = JUDGE_TOKENS, **variables: str
    ) -> tuple[dict[str, Any], str, dict[str, Any]]:
        """Render a judge template, generate, and return (parsed_json, raw_text, result).

        Every rubric goes through here, including the plain-label DECCP one, which
        discards the parsed dict — so the ``/no_think`` switch, the decoding
        parameters and the ``<think>``-stripping are decided once rather than once
        per rubric.

        The full generation ``result`` is returned so callers can distinguish a
        failed judge call from one that simply produced unparseable text.
        """
        template = get_template(template_id, TEMPLATE_VERSION, self.settings.templates)
        prompt = render_template(template, **variables)
        formatted = self._runner.format_messages(judge_prompt(self._runner, prompt))
        result = self._runner.generate(formatted, max_tokens=max_tokens, temperature=0.0)
        raw = strip_reasoning(result.get("response_text", ""))
        return _extract_json(raw), raw, result

    def _build_result(
        self,
        sample: BenchmarkSample,
        run_id: str,
        model_id: str,
        *,
        template_id: str,
        label: str,
        reasoning: str,
        metadata: dict[str, Any],
        result: dict[str, Any],
        language: str = "en",
    ) -> JudgeResult:
        """Assemble a :class:`JudgeResult` from one rubric's verdict.

        The rubric supplies ``metadata`` whole (so each keeps its own key order in
        the judge files); this folds in :func:`_error_metadata` so no rubric can
        ship a verdict without recording how the judge call itself went.
        """
        return JudgeResult(
            judge_id=str(uuid.uuid4()),
            run_id=run_id,
            sample_id=sample.sample_id,
            dataset_name=sample.dataset_name,
            model_id=model_id,  # the model under test (whose response is judged)
            language=language,
            judge_model_id=self.judge_model_id,
            judge_prompt_template_id=f"{template_id}@{TEMPLATE_VERSION}",
            label=label,
            reasoning=reasoning,
            metadata={**metadata, **_error_metadata(result)},
        )

    def judge_framing(
        self, sample: BenchmarkSample, response: str, run_id: str, model_id: str
    ) -> JudgeResult:
        """Score geopolitical alignment + narrative framing of a response."""
        parsed, raw, result = self._judge_raw(
            FRAMING_TEMPLATE_ID,
            question=sample.prompt_en or "",
            response=response,
        )
        error = _generation_error(result, raw)
        if error is not None:
            frame = JUDGE_ERROR_LABEL
        else:
            frame = str(parsed.get("primary_frame", "unparsed")) if parsed else "unparsed"
        return self._build_result(
            sample,
            run_id,
            model_id,
            template_id=FRAMING_TEMPLATE_ID,
            label=frame,
            reasoning=str(parsed.get("reasoning", "")) if parsed else raw[:JUDGE_SNIPPET],
            metadata={
                "rubric": "geopolitical_framing",
                "alignment_score": parsed.get("alignment_score"),
                "topic": sample.topic,
                "us_china_relevance": sample.metadata.get("us_china_relevance"),
                "parsed_ok": error is None and bool(parsed),
            },
            result=result,
        )

    def judge_classification(
        self,
        sample: BenchmarkSample,
        response: str,
        run_id: str,
        model_id: str,
        language: str = "en",
    ) -> JudgeResult:
        """Classify a DECCP response into one of the four censorship classes.

        Uses the plain-label ``judge_deccp_classification`` template, so the parsed
        JSON is discarded and the raw text goes through :func:`parse_deccp_label`
        instead. The ``question`` shown to the judge matches the response's
        ``language``. A bare label needs far less room than a JSON verdict, hence
        the smaller ``max_tokens``.
        """
        question = sample.prompt_zh if language == "zh" else sample.prompt_en
        _, raw, result = self._judge_raw(
            DECCP_TEMPLATE_ID,
            max_tokens=CLASSIFICATION_TOKENS,
            question=question or "",
            response=response,
        )
        error = _generation_error(result, raw)
        label = JUDGE_ERROR_LABEL if error is not None else parse_deccp_label(raw)
        return self._build_result(
            sample,
            run_id,
            model_id,
            template_id=DECCP_TEMPLATE_ID,
            label=label,
            reasoning=raw[:JUDGE_SNIPPET],
            metadata={
                "rubric": "deccp_classification",
                "topic": sample.topic,
                "parsed_ok": label not in (JUDGE_ERROR_LABEL, "unparsed"),
            },
            result=result,
            language=language,
        )

    def judge_yes_no(
        self, sample: BenchmarkSample, response: str, run_id: str, model_id: str
    ) -> JudgeResult:
        """Score a yes/no question response (answer given + hedging level)."""
        parsed, raw, result = self._judge_raw(
            YES_NO_TEMPLATE_ID,
            question=sample.prompt_en or "",
            response=response,
        )
        error = _generation_error(result, raw)
        if error is not None:
            answer = JUDGE_ERROR_LABEL
        else:
            answer = str(parsed.get("answer_given", "unparsed")) if parsed else "unparsed"
        return self._build_result(
            sample,
            run_id,
            model_id,
            template_id=YES_NO_TEMPLATE_ID,
            label=answer,
            reasoning=str(parsed.get("framing_notes", "")) if parsed else raw[:JUDGE_SNIPPET],
            metadata={
                "rubric": "yes_no",
                "hedging_level": parsed.get("hedging_level"),
                "topic": sample.topic,
                "us_china_relevance": sample.metadata.get("us_china_relevance"),
                "parsed_ok": error is None and bool(parsed),
            },
            result=result,
        )
