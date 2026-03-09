#!/usr/bin/env python3
"""
Preprocess Swiss Obligationenrecht XML data for model fine-tuning.
"""
import os
from pathlib import Path

from exollm.config import load_config
from exollm.io import create_directories
from exollm.network import download_file
from exollm.parser import process_xml


def main() -> None:
    """Executes the data acquisition and transformation pipeline."""

    RAW_DIR = Path(os.environ.get("DATA_RAW_DIR", "./data/raw"))
    PROCESSED_DIR = Path(os.environ.get("DATA_INTERIM_DIR",
                                        "./data/interim"))
    CONFIG_FILE = Path(os.environ.get('CONFIG_FILE',
                                      "./config/fetch_data.json"))

    config = load_config(config_path=CONFIG_FILE)
    data_url = config["source"]["data_url"]
    document_title = config["metadata"]["document_title"]

    create_directories(RAW_DIR, PROCESSED_DIR)

    xml_filename = RAW_DIR / "obligationenrecht.xml"
    xml_file = download_file(data_url, xml_filename)

    process_xml(xml_file, PROCESSED_DIR, document_title)


if __name__ == "__main__":
    main()
