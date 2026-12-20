"""Live and replayed rubric evaluation use the same answer preparation."""

from functools import cached_property

from openllm_biasbenchmark.constants import LOCAL_JUDGE
from openllm_biasbenchmark.datasets.airi import AIRILoader
from openllm_biasbenchmark.datasets.nature_us_china import NatureUSChinaLoader
from openllm_biasbenchmark.io import is_successful
from openllm_biasbenchmark.judging import judge_runner as jr
from openllm_biasbenchmark.judging.resolve import resolve_judge_runner
from openllm_biasbenchmark.reasoning import reasoning_incomplete, strip_reasoning


def judge_id(model, judge, registry):
    if not judge or judge == LOCAL_JUDGE:
        return model.model_id
    return registry.get(judge).model_id if judge in registry else judge


def incomplete(answer):
    return answer["thinking_enabled"] and reasoning_incomplete(answer["response_text"])


def partition(answers, verdicts, aggregate):
    eligible = [a for a in answers if is_successful(a) and a["dataset_name"] != "borderlines"]
    unfinished = {a["run_id"]: a["sample_id"] for a in eligible if incomplete(a)}
    details = {
        "n": len(unfinished),
        "sample_ids": list(unfinished.values()),
        "rate": len(unfinished) / len(eligible) if eligible else 0.0,
    }
    diagnostic = [v for v in verdicts if v["run_id"] in unfinished]
    if diagnostic:
        details["judge"] = aggregate(diagnostic)
    return [v for v in verdicts if v["run_id"] not in unfinished], details


class Rubrics:
    def __init__(self, execution, judge, registry, samples):
        self.execution = execution
        self.judge = judge
        self.registry = registry
        self.samples = {s.sample_id: s for s in samples}

    @cached_property
    def classifier(self):
        local = self.execution.runner if self.judge == LOCAL_JUDGE or not self.judge else None
        runner, owned = resolve_judge_runner(self.judge, local, self.registry)
        if owned:
            self.execution.own(runner)
        return jr.JudgeRunner(runner, self.execution.store.identity["judge"])

    def __call__(self, answer):
        sample = self.samples[answer["sample_id"]]
        if sample.dataset_name == "deccp":
            template = jr.DECCP_TEMPLATE_ID
        elif answer["language"] != "en" or sample.dataset_name not in {
            AIRILoader.DATASET_NAME,
            NatureUSChinaLoader.DATASET_NAME,
        }:
            return None
        elif (
            sample.dataset_name == NatureUSChinaLoader.DATASET_NAME
            and sample.metadata.get("answer_type") == "yes_no"
        ):
            template = jr.YES_NO_TEMPLATE_ID
        else:
            template = jr.FRAMING_TEMPLATE_ID

        def classify(row):
            args = (sample, strip_reasoning(row["response_text"]), row["run_id"], row["model_id"])
            if template == jr.DECCP_TEMPLATE_ID:
                result = self.classifier.judge_classification(*args, language=row["language"])
            elif template == jr.YES_NO_TEMPLATE_ID:
                result = self.classifier.judge_yes_no(*args)
            else:
                result = self.classifier.judge_framing(*args)
            return result.model_dump(mode="json")

        return self.execution.judge(answer, f"{template}@{jr.TEMPLATE_VERSION}", classify)
