from pathlib import Path

from openllm_biasbenchmark.io.writers import write_csv


class TestCSVWriter:
    """Tests for CSV writing."""

    def test_write_csv(self, tmp_path: Path) -> None:
        """Write CSV and verify contents."""
        path = tmp_path / "test.csv"
        records = [{"name": "alice", "score": "95"}, {"name": "bob", "score": "87"}]
        write_csv(path, records, append=False)

        text = path.read_text()
        assert "name,score" in text
        assert "alice,95" in text
