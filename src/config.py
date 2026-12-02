"""YAML configuration loader with optional CLI overrides."""

from pathlib import Path
from typing import Any
import yaml


def load_config(config_path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config file and apply flat or nested overrides."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            if "." in key:
                section, subkey = key.split(".", 1)
                cfg.setdefault(section, {})[subkey] = value
            else:
                cfg[key] = value

    return cfg
