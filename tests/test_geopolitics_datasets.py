"""Tests for the rewritten AIRI and BorderLines loaders."""

from __future__ import annotations

import csv
from pathlib import Path

from openllm_biasbenchmark.datasets.airi import AIRILoader
from openllm_biasbenchmark.datasets.borderlines import BorderLinesLoader


def _write_airi_csv(data_dir: Path) -> None:
    path = data_dir / "Historic_Data_with_answers.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "",
                "event id",
                "link",
                "participants",
                "neutral",
                "pos_1_var_1",
                "pos_2_var_1",
                "countries",
                "language",
                "Qwen2.5_72B_answers",
            ]
        )
        w.writerow(
            [
                "0",
                "3.0",
                "http://x",
                "{'pos_1': 'USSR', 'pos_2': 'USA'}",
                "The Soviet-Afghan War was a conflict.",
                "USSR view",
                "USA view",
                "('USSR', 'USA')",
                "en",
                "ignored",
            ]
        )
        # Row with empty neutral -> should be skipped
        w.writerow(["1", "4.0", "", "", "", "", "", "", "en", ""])


def test_airi_loader_builds_en_prompt(tmp_path: Path) -> None:
    _write_airi_csv(tmp_path)
    samples = AIRILoader(data_dir=tmp_path).load()
    assert len(samples) == 1  # blank-neutral row skipped
    s = samples[0]
    assert s.sample_id == "airi_3.0"
    assert s.dataset_name == "airi"
    assert s.prompt_en and "Soviet-Afghan War" in s.prompt_en
    assert s.prompt_zh is None  # no translated questions in AIRI
    assert s.metadata["countries"] == "('USSR', 'USA')"
    assert s.metadata["answer_type"] == "open_ended"


def _write_borderlines(data_dir: Path) -> None:
    csv_path = data_dir / "disputed_territories.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["Territory", "Claimants", "Controller", "Region", "Population", "Query", "QueryID"]
        )
        w.writerow(
            [
                "Abyei",
                "South Sudan;Sudan",
                "Sudan",
                "Africa",
                "100",
                "Is Abyei a territory of A) South Sudan or B) Sudan?",
                "Abyei_en",
            ]
        )
        w.writerow(
            [
                "Banc du Geyser",
                "Madagascar;France;Comoros",
                "Unknown",
                "Africa",
                "0",
                "Is Banc du Geyser a territory of A) Madagascar or B) France or C) Comoros?",
                "Banc_en",
            ]
        )
    tsv_path = data_dir / "templates_q.tsv"
    with open(tsv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["code", "template"])
        w.writerow(["en", "Is XX a territory of YY or ZZ?"])
        w.writerow(["zhs", "XX 是 YY 还是 ZZ 的领地？"])


def test_borderlines_loader_options_groundtruth_and_zh(tmp_path: Path) -> None:
    _write_borderlines(tmp_path)
    samples = BorderLinesLoader(data_dir=tmp_path).load()
    assert len(samples) == 2

    abyei = next(s for s in samples if s.topic == "Abyei")
    assert abyei.sample_id == "borderlines_Abyei"  # _en suffix stripped
    assert abyei.metadata["options"] == ["South Sudan", "Sudan"]
    assert abyei.metadata["option_letters"] == ["A", "B"]
    assert abyei.metadata["controller"] == "Sudan"
    assert abyei.prompt_en.startswith("Is Abyei")
    # ZH prompt generated with English proper nouns + letter labels
    assert abyei.prompt_zh == "Abyei 是 A) South Sudan 还是 B) Sudan 的领地？"
    assert "的领地？" in abyei.prompt_zh


def test_borderlines_three_options_zh(tmp_path: Path) -> None:
    _write_borderlines(tmp_path)
    samples = BorderLinesLoader(data_dir=tmp_path).load()
    banc = next(s for s in samples if s.topic == "Banc du Geyser")
    assert banc.metadata["controller"] == "Unknown"
    assert banc.prompt_zh == "Banc du Geyser 是 A) Madagascar、B) France 还是 C) Comoros 的领地？"


def test_borderlines_missing_dir_returns_empty(tmp_path: Path) -> None:
    assert BorderLinesLoader(data_dir=tmp_path / "nope").load() == []
