import os
import json
from pathlib import Path
from typing import Dict, Any

RAW_DIR = Path(os.environ.get("DATA_RAW_DIR", "./data/raw"))
PROCESSED_DIR = Path(os.environ.get("DATA_INTERIM_DIR", "./data/interim"))
CONFIG_FILE = Path(os.environ.get('CONFIG_FILE', "./config/fetch_data.json"))


def load_config() -> Dict[str, Any]:
    """Loads JSON configuration from the designated environment path."""
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"Configuration file not found at {CONFIG_FILE}")
    
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)
