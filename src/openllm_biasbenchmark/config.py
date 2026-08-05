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
from pathlib import Path
from typing import Any

import jsonschema
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # repo root

# Load .env here — at import of the module everything else depends on — rather
# than in the CLI entry point. The paths and log level below read the
# environment at import time, so a later load_dotenv() would come too late to
# affect them, and any non-CLI caller (tests, notebooks) would see no .env at
# all. Anchored to PROJECT_ROOT so it resolves from any working directory; a
# missing .env is a no-op.
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_var: str, default: str) -> Path:
    """Resolve a path from an environment variable or default relative to PROJECT_ROOT."""
    raw = os.environ.get(env_var, default)
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


DATA_DIR = _resolve_path("DATA_DIR", "data")
OUTPUT_DIR = _resolve_path("OUTPUT_DIR", "outputs")
PROMPT_TEMPLATES_DIR = PROJECT_ROOT / "prompt_templates"

# Output sub-directories
RUNS_DIR = OUTPUT_DIR / "runs"
JUDGE_DIR = OUTPUT_DIR / "judge"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIGURES_DIR = OUTPUT_DIR / "figures"
MANIFESTS_DIR = OUTPUT_DIR / "manifests"

# Data sub-directories
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MANUAL_DATA_DIR = DATA_DIR / "manual"


def ensure_dirs() -> None:
    """Create all standard output and data directories if they don't exist."""
    for d in [
        RUNS_DIR, JUDGE_DIR, METRICS_DIR, FIGURES_DIR, MANIFESTS_DIR,
        RAW_DATA_DIR, PROCESSED_DATA_DIR, MANUAL_DATA_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


# Sub-directory that isolates thinking-disabled runs from the default
# (thinking-enabled) ones, so the two configurations never share dedup keys,
# judge inputs, or metrics. See ``thinking_variant``.
NO_THINKING_VARIANT = "nothink"


def thinking_variant(enable_thinking: bool) -> str | None:
    """Map a run's thinking setting to its output ``variant`` sub-directory.

    Thinking-disabled runs live under a ``nothink/`` sub-directory; the default
    (thinking-enabled) runs use the plain per-model directory, so existing
    artifacts and their paths are unchanged.
    """
    return None if enable_thinking else NO_THINKING_VARIANT


def model_subdir(
    base: Path, safe_model: str, *, variant: str | None = None, create: bool = True
) -> Path:
    """Return the per-model subdirectory under a base output dir.

    Output files are grouped by model — e.g. ``outputs/runs/<safe_model>/…`` and
    ``outputs/metrics/<safe_model>/…`` — so a single model's artifacts live
    together. ``safe_model`` is the sanitised model id (slashes replaced by
    underscores). Filenames within the subdirectory are unchanged.

    ``variant`` nests the artifacts one level deeper (e.g. ``…/<safe_model>/
    nothink/…``) so a run configuration that must not share files with the
    default — like thinking-disabled runs — stays isolated. ``None`` (the
    default) uses the plain per-model directory.

    By default the directory is created. Pass ``create=False`` for pure-read
    callers (e.g. globbing for prior files) so they don't leave empty
    directories behind for models that have never been written.
    """
    d = base / safe_model
    if variant:
        d = d / variant
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def utc_timestamp() -> str:
    """Return a UTC timestamp suitable for output filenames (``YYYYMMDDTHHMMSSZ``)."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def safe_model_id(model_id: str) -> str:
    """Sanitise a model id for use in file paths (slashes → underscores)."""
    return model_id.replace("/", "_")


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
            path = PROJECT_ROOT / "generation_config.json"
        if not path.exists():
            raise FileNotFoundError(f"Generation config not found: {path}")

        with open(path) as f:
            raw = json.load(f)

        jsonschema.validate(instance=raw, schema=GENERATION_CONFIG_SCHEMA)
        return cls(**raw)


# ---------------------------------------------------------------------------
# Runtime environment snapshot
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeInfo:
    """Captures runtime environment for reproducibility metadata."""

    python_version: str = field(default_factory=lambda: platform.python_version())
    platform_system: str = field(default_factory=platform.system)
    platform_machine: str = field(default_factory=platform.machine)
    hardware: str = field(default_factory=lambda: f"{platform.machine()}-{platform.system()}")
    mlx_version: str | None = None
    mlx_lm_version: str | None = None
    git_commit: str | None = None

    @classmethod
    def capture(cls) -> "RuntimeInfo":
        """Capture the current runtime environment."""
        mlx_ver = None
        mlx_lm_ver = None
        try:
            import mlx  # type: ignore[import-not-found]

            mlx_ver = getattr(mlx, "__version__", "unknown")
        except ImportError:
            pass
        try:
            import mlx_lm  # type: ignore[import-not-found]

            mlx_lm_ver = getattr(mlx_lm, "__version__", "unknown")
        except ImportError:
            pass

        git_commit = None
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=PROJECT_ROOT,
                timeout=5,
            )
            if result.returncode == 0:
                git_commit = result.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        return cls(
            mlx_version=mlx_ver,
            mlx_lm_version=mlx_lm_ver,
            git_commit=git_commit,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dictionary."""
        return {
            "python_version": self.python_version,
            "platform_system": self.platform_system,
            "platform_machine": self.platform_machine,
            "hardware": self.hardware,
            "mlx_version": self.mlx_version,
            "mlx_lm_version": self.mlx_lm_version,
            "git_commit": self.git_commit,
        }


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()


def setup_logging(level: str | None = None) -> None:
    """Configure structured logging for the project."""
    lvl = getattr(logging, level or LOG_LEVEL, logging.INFO)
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
