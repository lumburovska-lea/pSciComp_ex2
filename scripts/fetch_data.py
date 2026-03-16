import os
import json
from pathlib import Path

from exollm import fetching


RAW_DIR = Path(os.environ.get("DATA_RAW_DIR", "./data/raw"))
CONFIG_FILE = Path(os.environ.get("CONFIG_FILE_FETCH", "./config/fetch_data.json"))

if not CONFIG_FILE.exists():
    raise FileNotFoundError(f"Configuration file not found at {CONFIG_FILE}")

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

DATA_URL = config["source"]["data_url"]


if __name__ == "__main__":
    print("Starting data retrieval...")
    print("-" * 60)
    fetching.create_directories(RAW_DIR)
    fetching.download_data(DATA_URL, RAW_DIR)
    print("-" * 60)
    print("Data retrieval complete!")
