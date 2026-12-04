from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path | str | None = None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve(relative: str) -> Path:
    return ROOT / relative
