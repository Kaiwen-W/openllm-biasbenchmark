"""Shared generation, scoring and judging stages for durable benchmark runs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import cached_property, partial

import click
from tqdm import tqdm

from openllm_biasbenchmark.config import GenerationConfig, RuntimeInfo
from openllm_biasbenchmark.io import is_successful
from openllm_biasbenchmark.io.storage import RunStore, answer_key, verdict_key
from openllm_biasbenchmark.models.base import ModelRunner
from openllm_biasbenchmark.models.registry import ModelConfig
from openllm_biasbenchmark.pipelines.common import build_generation_result
from openllm_biasbenchmark.utils.tokens import print_token_usage


@dataclass(frozen=True)
class Prompt:
    sample_id: str
    dataset: str
    language: str
    template: str
    text: str
    max_tokens: int
    thinking_enabled: bool


class Execution:
    """Resolve only selected keys. Load runners on the first actual cache miss."""

    def __init__(
        self,
        store: RunStore,
        model: ModelConfig,
        config: GenerationConfig,
        runtime: RuntimeInfo,
        load: Callable[[], ModelRunner],
    ):
        self.store = store
        self.model = model
        self.config = config
        self.runtime = runtime
        self.load = load
        self.resources = ExitStack()
        self.runners: list[ModelRunner] = []

    def own(self, runner: ModelRunner) -> ModelRunner:
        self.resources.callback(runner.unload_model)
        self.runners.append(runner)
        return runner

    @cached_property
    def runner(self) -> ModelRunner:
        return self.own(self.load())

    def generate(self, prompt: Prompt) -> dict:
        cfg = self.config
        budget = self.model.token_budget(prompt.max_tokens)
        key = answer_key(
            self.model.model_id,
            prompt.sample_id,
            prompt.language,
            prompt.template,
            seed=cfg.seed,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=budget,
            thinking_enabled=prompt.thinking_enabled,
        )

        def produce():
            formatted = self.runner.format_messages(
                prompt.text, enable_thinking=prompt.thinking_enabled
            )
            result = self.runner.generate(
                formatted,
                max_tokens=budget,
                seed=cfg.seed,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                timeout_seconds=cfg.max_generation_time_seconds,
            )
            record = build_generation_result(
                result,
                model_config=self.model,
                runtime_info=self.runtime,
                gen_config=cfg,
                sample_id=prompt.sample_id,
                dataset_name=prompt.dataset,
                language=prompt.language,
                prompt_template_id=prompt.template,
                user_prompt=prompt.text,
                raw_prompt_text=formatted,
                max_tokens=budget,
            )
            return dict(**record.model_dump(mode="json"), thinking_enabled=prompt.thinking_enabled)

        return self.store.generations.resolve(key, produce)

    def judge(self, answer: dict, template: str, classify: Callable[[dict], dict]) -> dict:
        key = verdict_key(answer["run_id"], self.store.identity["judge"], template)
        return self.store.judgments.resolve(key, partial(classify, answer))

    def run(
        self,
        prompts: Iterable[Prompt],
        *,
        prompt_count: int,
        replay: list[dict] | None = None,
        settings: dict,
        summarize: Callable[[list[dict], list[dict], list[dict]], tuple[dict, list[dict] | None]],
        score: Callable[[list[dict]], list[dict]] | None = None,
        judge: Callable[[dict], dict | None] | None = None,
    ) -> dict:
        status = "error"
        try:
            with self.resources:
                answers = (
                    replay
                    if replay is not None
                    else [
                        self.generate(p)
                        for p in tqdm(prompts, total=prompt_count, desc="Generating")
                    ]
                )
                if self.store.identity["benchmark"] in {"geopolitics", "deccp"}:
                    settings["answer_ids"] = [a["run_id"] for a in answers]
                successes = [a for a in answers if is_successful(a)]
                scores = score(successes) if score else []
                judgments = []
                if judge:
                    for answer in tqdm(successes, desc="Judging"):
                        verdict = judge(answer)
                        if verdict is not None:
                            judgments.append(verdict)
                metrics, rows = summarize(answers, scores, judgments)
                counts = self.store.counts()
                identity = dict(self.store.identity)
                metrics.update(judge_model_id=identity.pop("judge"), counts=counts, **identity)
                failed = sum(c["failed"] for c in counts.values())
                self.store.report(metrics, rows)
                usage = Counter()
                for runner in self.runners:
                    usage.update(runner.token_usage())
                print_token_usage(usage)
                for stage, values in counts.items():
                    total = values["generated"] + values["skipped"]
                    details = " ".join(f"{k}={v}" for k, v in values.items())
                    click.echo(f"{stage} total={total} {details}")
            status = "partial" if failed else "success"
            return metrics
        except KeyboardInterrupt:
            status = "interrupted"
            saved = sum(c["generated"] for c in self.store.counts().values())
            click.echo(
                f"Interrupted. {saved} records saved. Re-run the same command to continue.",
                err=True,
            )
            raise
        finally:
            self.store.finish(self.runtime.git_commit, {**asdict(self.config), **settings}, status)
