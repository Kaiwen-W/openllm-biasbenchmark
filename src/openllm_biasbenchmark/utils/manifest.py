"""Record the packages that affect benchmark outcomes."""

from openllm_biasbenchmark.config import package_version


def package_versions() -> dict[str, str]:
    packages = (
        "openllm-biasbenchmark",
        "mlx",
        "mlx-lm",
        "datasets",
        "transformers",
        "sentence-transformers",
        "bert-score",
        "evaluate",
        "deepeval",
        "pydantic",
        "openai",
    )
    return {name: v for name in packages if (v := package_version(name)) is not None}
