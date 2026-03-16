import os
import json
from pathlib import Path

from exollm import fetching, parsing, data


RAW_DIR = Path(os.environ.get("DATA_RAW_DIR", "./data/raw"))
PROCESSED_DIR = Path(os.environ.get("DATA_DIR", "./data/interim"))
PARQUET_PATH = Path(os.environ.get("PARQUET_PATH", "./data/processed/obligationenrecht_corpus.parquet"))
CONFIG_FILE = Path(os.environ.get("CONFIG_FILE_FETCH", "./config/fetch_data.json"))

if not CONFIG_FILE.exists():
    raise FileNotFoundError(f"Configuration file not found at {CONFIG_FILE}")

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

DOCUMENT_TITLE = config["metadata"]["document_title"]


if __name__ == "__main__":
    print("Starting preprocessing pipeline...")
    print("-" * 60)

    fetching.create_directories(PROCESSED_DIR)

    xml_file = RAW_DIR / "obligationenrecht.xml"
    if not xml_file.exists():
        raise FileNotFoundError(
            f"Raw XML not found at {xml_file}. Run fetch_data.py first."
        )

    parsing.process_xml(xml_file, DOCUMENT_TITLE, PROCESSED_DIR)

    print("Converting .txt files to Parquet...")
    data.txt_to_parquet(PROCESSED_DIR, PARQUET_PATH)

    print("-" * 60)
    print("Preprocessing complete!")
