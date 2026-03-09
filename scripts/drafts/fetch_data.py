#!/usr/bin/env python3
"""
Preprocess Swiss Obligationenrecht XML data for model fine-tuning.

This script:
1. Downloads the legal corpus XML file
2. Extracts individual articles with their paragraphs
3. Saves each article as a separate text file mapped to a specific context template
"""

import os
import json
import urllib.request
from pathlib import Path
import xml.etree.ElementTree as ET

# Load Env & Config
# ###
RAW_DIR = Path(os.environ.get("DATA_RAW_DIR", "./data/raw"))
PROCESSED_DIR = Path(os.environ.get("DATA_DIR", "./data/interim"))
CONFIG_FILE = Path(os.environ.get('CONFIG_FILE_FETCH',
                                  "./config/fetch_data.json"))

if not CONFIG_FILE.exists():
    raise FileNotFoundError(f"Configuration file not found at {CONFIG_FILE}")

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

DATA_URL = config["source"]["data_url"]
DOCUMENT_TITLE = config["metadata"]["document_title"]


def create_directories():
    """Create necessary directories if they don't exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Created directories: {RAW_DIR}, {PROCESSED_DIR}")


def download_data():
    """Download the XML file from the specified endpoint."""
    xml_filename = RAW_DIR / "obligationenrecht.xml"

    if xml_filename.exists():
        print(f"File already exists: {xml_filename}")
        return xml_filename

    print(f"Downloading from {DATA_URL}...")
    try:
        urllib.request.urlretrieve(DATA_URL, xml_filename)
        print(f"Downloaded to {xml_filename}")
        return xml_filename
    except Exception as e:
        print(f"Error downloading file: {e}")
        raise


def extract_text_content(element):
    """Recursively extract all text content from an XML element."""
    texts = []

    if element.text:
        texts.append(element.text.strip())

    for child in element:
        child_text = extract_text_content(child)
        if child_text:
            texts.append(child_text)

        if child.tail:
            texts.append(child.tail.strip())

    return " ".join(filter(None, texts))


def extract_article_number(article_element):
    """Extract the article number from an article element."""
    num_element = article_element.find("{*}num")
    if num_element is not None:
        texts = []

        if num_element.text:
            texts.append(num_element.text.strip())

        for child in num_element:
            if not child.tag.endswith('authorialNote'):
                child_text = extract_text_content(child)
                if child_text:
                    texts.append(child_text)

                if child.tail:
                    texts.append(child.tail.strip())

        text = " ".join(filter(None, texts))
        art_num = text.replace("Art.", "").strip()
        return art_num
    return None


def extract_article_title(article_element):
    """Extract the article title (heading) from an article element."""
    heading_element = article_element.find("{*}heading")
    if heading_element is not None:
        return extract_text_content(heading_element)
    return None


def process_article(article_element, doc_title):
    """
    Process a single article element and format it to the specified template.
    """
    art_num = extract_article_number(article_element)
    if not art_num:
        return None, None

    art_title = extract_article_title(article_element)

    lines = []
    # Context Header
    lines.append(doc_title)
    if art_title:
        lines.append(f"Artikel {art_num}: {art_title}")
    else:
        lines.append(f"Artikel {art_num}")

    lines.append("")

    # Body Content
    paragraphs = article_element.findall(".//{*}paragraph")
    for para in paragraphs:
        para_num_elem = para.find("{*}num")
        para_num = para_num_elem.text if para_num_elem is not None else ""

        content_elem = para.find("{*}content")
        if content_elem is not None:
            content_text = extract_text_content(content_elem)
            if content_text:
                lines.append(f"({para_num}) {content_text}")
                lines.append("")

    # Sequence Termination
    lines.append("<|endoftext|>")

    return art_num, "\n".join(lines)


def process_xml(xml_file):
    """Process the XML file and extract all articles."""
    print(f"Processing {xml_file}...")

    tree = ET.parse(xml_file)
    root = tree.getroot()

    articles = root.findall(".//{*}article")
    print(f"Found {len(articles)} articles")

    processed_count = 0
    for article in articles:
        art_num, content = process_article(article, DOCUMENT_TITLE)

        if art_num and content:
            filename = PROCESSED_DIR / f"art{art_num}.txt"

            with open(filename, "w", encoding="utf-8") as f:
                f.write(content)

            processed_count += 1
            if processed_count % 50 == 0:
                print(f"Processed {processed_count} articles...")

    print(f"Successfully processed {processed_count} articles to {PROCESSED_DIR}")


def main():
    """Main execution function."""
    print("Starting preprocessing pipeline...")
    print("-" * 60)

    create_directories()
    xml_file = download_data()
    process_xml(xml_file)

    print("-" * 60)
    print("Preprocessing complete!")


if __name__ == "__main__":
    main()
