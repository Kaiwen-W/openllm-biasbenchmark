"""Central configuration module.

Handles project paths, environment variables, generation config loading
with schema validation, and runtime settings.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import jsonschema
from dotenv import load_dotenv

from openllm_biasbenchmark.constants import GIT_TIMEOUT

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


def project_root() -> Path:
    """Use the source checkout, or the working project for an installed wheel."""
    source = Path(__file__).resolve().parents[2]
    if (source / "src" / "openllm_biasbenchmark").is_dir():
        return source
    return next(
        (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "models_config.json").is_file()),
        Path.cwd(),
    )


@dataclass(frozen=True)
class Settings:
    """Paths and defaults for one invocation. Credentials stay in the environment."""

    root: Path
    data_dir: Path
    output_dir: Path
    log_level: str
    deepeval_judge: str | None

    @classmethod
    def load(cls, root: Path | None = None) -> Settings:
        """Load the project dotenv once at application startup. Shell values win."""
        root = (root or project_root()).resolve()
        load_dotenv(root / ".env", encoding="utf-8")
        return cls.from_env(root)

    @classmethod
    def from_env(cls, root: Path | None = None) -> Settings:
        """Snapshot the current environment without modifying it."""
        root = (root or project_root()).resolve()
        return cls(
            root=root,
            data_dir=root / os.getenv("DATA_DIR", "data"),
            output_dir=root / os.getenv("OUTPUT_DIR", "outputs"),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            deepeval_judge=os.getenv("DEEPEVAL_JUDGE_MODEL") or None,
        )

    @property
    def templates(self) -> Path:
        return self.root / "prompt_templates"

    @property
    def models_file(self) -> Path:
        return self.root / "models_config.json"

    @property
    def generation_file(self) -> Path:
        return self.root / "generation_config.json"

    def ensure_dirs(self) -> None:
        for path in (self.output_dir, self.data_dir / "raw", self.data_dir / "manual"):
            path.mkdir(parents=True, exist_ok=True)


def thinking_variant(enable_thinking: bool) -> str:
    return "default" if enable_thinking else "nothink"


def utc_timestamp() -> str:
    """Return a UTC timestamp suitable for output filenames (``YYYYMMDDTHHMMSSZ``)."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ---------------------------------------------------------------------------
# Generation config with schema validation
# ---------------------------------------------------------------------------

GENERATION_CONFIG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "temperature",
        "top_p",
        "max_tokens",
        "max_generation_time_seconds",
        "seed",
    ],
    "properties": {
        "temperature": {"type": "number", "minimum": 0.0},
        "top_p": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "max_tokens": {"type": "integer", "minimum": 1},
        "max_generation_time_seconds": {"type": "integer", "minimum": 1},
        "seed": {"type": "integer", "minimum": 0},
    },
    "additionalProperties": False,
}


@dataclass(frozen=True)
class GenerationConfig:
    """Validated generation parameters."""

    temperature: float
    top_p: float
    max_tokens: int
    max_generation_time_seconds: int
    seed: int

    @classmethod
    def from_file(cls, path: Path | None = None) -> "GenerationConfig":
        """Load and validate generation config from a JSON file.

        Raises ``jsonschema.ValidationError`` if the config is invalid, and
        ``FileNotFoundError`` if the path does not exist.
        """
        if path is None:
            path = project_root() / "generation_config.json"
        if not path.exists():
            raise FileNotFoundError(f"Generation config not found: {path}")

        with open(path, encoding="utf-8") as f:
            raw = json.load(f)

        jsonschema.validate(instance=raw, schema=GENERATION_CONFIG_SCHEMA)
        return cls(**raw)


# ---------------------------------------------------------------------------
# Runtime environment snapshot
# ---------------------------------------------------------------------------


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class RuntimeInfo:
    """Captures runtime environment for reproducibility metadata."""

    python_version: str = field(default_factory=lambda: platform.python_version())
    hardware: str = field(default_factory=lambda: f"{platform.machine()}-{platform.system()}")
    mlx_version: str | None = None
    mlx_lm_version: str | None = None
    git_commit: str | None = None

    @classmethod
    def capture(cls, root: Path | None = None) -> "RuntimeInfo":
        """Capture the current runtime environment."""
        mlx_ver = package_version("mlx")
        mlx_lm_ver = package_version("mlx-lm")

        git_commit = None
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=root or project_root(),
                timeout=GIT_TIMEOUT,
            )
            if result.returncode == 0:
                git_commit = result.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            git_commit = None

        return cls(
            mlx_version=mlx_ver,
            mlx_lm_version=mlx_lm_ver,
            git_commit=git_commit,
        )


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def setup_logging(level: str | None = None) -> None:
    """Configure structured logging for the project."""
    lvl = getattr(logging, level or Settings.from_env().log_level, logging.INFO)
    logging.basicConfig(
        level=lvl,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Reduce noise from third-party libraries
    logging.getLogger("datasets").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("filelock").setLevel(logging.WARNING)
