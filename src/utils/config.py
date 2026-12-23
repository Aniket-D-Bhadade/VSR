"""Load configs/config.yaml and resolve relative paths to Path objects."""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path="configs/config.yaml"):
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Convert local paths to Path objects, but leave URLs as plain strings
    for key, value in cfg.get("paths", {}).items():
        if isinstance(value, str) and not value.startswith(("http://", "https://")):
            p = Path(value)
            cfg["paths"][key] = p if p.is_absolute() else PROJECT_ROOT / p

    return cfg
