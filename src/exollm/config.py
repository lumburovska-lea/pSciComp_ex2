import json
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: Path) -> Dict[str, Any]:
    """Loads JSON configuration from the designated environment path."""
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)
