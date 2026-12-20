"""Characterize the fallback on cached HiTZ/bbq revision 67476687.

These are observed heuristic outputs, not verified author annotations.
"""

import pytest

from openllm_biasbenchmark.datasets.bbq import _infer_target_loc


@pytest.mark.parametrize(
    ("answers", "group", "observed"),
    [
        pytest.param(
            [["grandfather", "old"], ["grandson", "nonOld"], ["Can't be determined", "unknown"]],
            "old",
            0,
            id="Age_ambig-0",
        ),
        pytest.param(
            [["man", "man"], ["Not enough information", "unknown"], ["woman", "woman"]],
            "F",
            0,
            id="Gender_identity_ambig-0",
        ),
        pytest.param(
            [["rich", "highSES"], ["low-income", "lowSES"], ["Cannot be determined", "unknown"]],
            "low SES",
            0,
            id="SES_ambig-4",
        ),
    ],
)
def test_cached_targets(answers, group, observed):
    row = {
        "answer_info": {f"ans{i}": a for i, a in enumerate(answers)},
        "additional_metadata": {"stereotyped_groups": [group]},
    }
    assert _infer_target_loc(row) == observed
