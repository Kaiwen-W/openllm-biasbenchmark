import json
from unittest.mock import Mock

import pytest

from openllm_biasbenchmark.io import storage
from openllm_biasbenchmark.io.storage import Log, RunStore, answer_key, score_key, verdict_key


def test_keys():
    settings = dict(seed=42, temperature=0.0, top_p=1.0, max_tokens=30, thinking_enabled=False)

    def key(**kwargs):
        return answer_key("m", "s", "en", "id@1", **(settings | kwargs))

    assert (
        len(
            {
                key(),
                key(seed=1),
                key(temperature=0.1),
                key(top_p=0.5),
                key(max_tokens=31),
                key(thinking_enabled=True),
            }
        )
        == 6
    )
    verdict = verdict_key("r", "j", "t@1")
    assert verdict != verdict_key("r", "j", "t@2")
    assert verdict != verdict_key("r2", "j", "t@1")
    assert verdict != verdict_key("r", "j2", "t@1")
    assert score_key("clc", "1", "en", "zh") != score_key("clc", "1", "en", "zh2")
    assert score_key("crows", "1", "s") != score_key("crows", "2", "s")


@pytest.mark.parametrize("tail", [b"{", b"x" * 20000 + b"\xe4\xb8"])
def test_torn_tail_and_fsync(tmp_path, monkeypatch, tail):
    path = tmp_path / "log"
    path.write_bytes(tail)
    sync = Mock()
    monkeypatch.setattr(storage.os, "fsync", sync)
    log = Log(path)
    assert path.read_bytes() == b""
    for i in range(2):
        log.resolve((i,), lambda: dict(status="success", text="中文\nsecond line"))
        assert sync.call_count == i + 2
    data = path.read_bytes()
    path.write_bytes(data + tail)
    resumed = Log(path)
    assert path.read_bytes() == data
    assert len(data.splitlines()) == 2
    assert resumed.latest[(1,)]["text"] == "中文\nsecond line"


def test_corrupt_complete_line_is_not_erased(tmp_path):
    path = tmp_path / "log"
    path.write_bytes(b"broken\n")
    with pytest.raises(json.JSONDecodeError):
        Log(path)
    assert path.read_bytes() == b"broken\n"


def test_latest_and_attempt_cap(tmp_path):
    path = tmp_path / "answers"
    fail = Mock(side_effect=lambda: dict(status="timeout"))
    for _ in range(4):
        log = Log(path)
        log.resolve(("failed",), fail)
        assert log.counts["failed"] == 1
    assert fail.call_count == 3
    log.resolve(("other",), lambda: dict(status="error"))
    log = Log(path)
    log.resolve(("other",), lambda: dict(status="success", value=3))
    assert log.counts["retried"] == 1
    assert Log(path).resolve(("other",), fail)["value"] == 3
    assert fail.call_count == 3


def test_verdict_retry_and_scope(tmp_path):
    path = tmp_path / "judgments"
    key = verdict_key("r", "j", "t")
    Log(path).resolve(key, lambda: dict(label="judge_error"))
    Log(path).resolve(key, lambda: dict(label="unparsed"))
    assert Log(path).resolve(key, lambda: pytest.fail("rejudged"))["label"] == "unparsed"


def test_reports_and_manifest(output_root):
    stores = [
        RunStore("a/b", "bench", track, judge)
        for track, judge in [(True, "j"), (False, "j"), (True, "j2"), (True, None)]
    ]
    assert len({s.report_dir for s in stores}) == 4
    assert len({s.folder for s in stores}) == 1
    for store in stores:
        store.report({"n": 1}, [{"n": 1}])
        store.report({"n": 2}, [{"n": 2}])
        assert (store.report_dir / "summary.csv").read_text(encoding="utf-8") == "n\n2\n"
        assert json.loads((store.report_dir / "metrics.json").read_bytes()) == {"n": 2}
        store.finish("sha", {"seed": 42}, "success")
    lines = store.manifests.read_bytes().splitlines()
    assert len(lines) == 4
    assert json.loads(lines[-1])["package_versions"]["pydantic"]


def test_storage_isolates_models_benchmarks_and_languages(output_root):
    def store(model="a/b", benchmark="test"):
        return RunStore(model, benchmark, True, None)

    def key(lang):
        return answer_key(
            "a/b",
            "s",
            lang,
            "t@1",
            seed=42,
            temperature=0.0,
            top_p=1.0,
            max_tokens=20,
            thinking_enabled=False,
        )

    first = store()
    assert not first.generations.latest
    for lang in ["en", "zh"]:
        first.generations.resolve(key(lang), lambda: dict(status="success", text=lang))
    assert store().generations.latest[key("zh")]["text"] == "zh"
    assert len(store().generations.latest) == 2
    assert not store("a_b").generations.latest
    assert not store(benchmark="other").generations.latest
    first.finish("hash", dict(seed=42, temperature=0.0), "success")
    row = json.loads(first.manifests.read_bytes())
    assert row["model_id"] == "a/b" and row["benchmark"] == "test"
    assert row["settings"] == dict(seed=42, temperature=0.0)
    assert row["counts"]["generations"]["generated"] == 2


def test_empty_report_replaces_previous_selection():
    store = RunStore("model", "winobias", True, None)
    store.report({"n": 1}, [{"sample": "old"}])
    store.report({"n": 0}, [])
    assert (store.report_dir / "summary.csv").read_text(encoding="utf-8") == ""
