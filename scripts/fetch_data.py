#!/usr/bin/env python3
"""
Preprocess Swiss Obligationenrecht XML data for model fine-tuning.
"""

from exollm.config import RAW_DIR, PROCESSED_DIR, load_config
from exollm.io import create_directories
from exollm.network import download_file
from exollm.parser import process_xml


def main() -> None:
    """Executes the data acquisition and transformation pipeline."""
    config = load_config()
    data_url = config["source"]["data_url"]
    document_title = config["metadata"]["document_title"]

    create_directories(RAW_DIR, PROCESSED_DIR)

    xml_filename = RAW_DIR / "obligationenrecht.xml"
    xml_file = download_file(data_url, xml_filename)

    process_xml(xml_file, PROCESSED_DIR, document_title)


if __name__ == "__main__":
    main()
