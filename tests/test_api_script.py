"""Check the paid probe statically so it can never make a call during tests."""

import ast
from pathlib import Path


def test_loads_dotenv_before_credentials():
    script = Path(__file__).parents[1] / "scripts" / "api_test.py"
    tree = ast.parse(script.read_text(encoding="utf-8"))
    calls = {
        n.func.id: n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert calls["load_dotenv"] < min(calls["_resolve_api_key"], calls["_resolve_base_url"])
    assert "scripts/api_test.py" in ast.get_docstring(tree)
