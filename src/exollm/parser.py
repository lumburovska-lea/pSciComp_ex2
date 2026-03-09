import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple


def extract_text_content(element: ET.Element) -> str:
    """Recursively extracts text nodes from an XML element tree."""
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


def extract_article_number(article_element: ET.Element) -> Optional[str]:
    """Isolates the article identifier from the corresponding XML node."""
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


def extract_article_title(article_element: ET.Element) -> Optional[str]:
    """Retrieves the heading node content for a given article element."""
    heading_element = article_element.find("{*}heading")
    if heading_element is not None:
        return extract_text_content(heading_element)
    return None


def process_article(article_element: ET.Element, doc_title: str) -> Tuple[Optional[str], Optional[str]]:
    """Transforms a raw article XML element into the target sequence format."""
    art_num = extract_article_number(article_element)
    if not art_num:
        return None, None

    art_title = extract_article_title(article_element)

    lines = [doc_title]
    if art_title:
        lines.append(f"Artikel {art_num}: {art_title}")
    else:
        lines.append(f"Artikel {art_num}")

    lines.append("")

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

    lines.append("<|endoftext|>")
    return art_num, "\n".join(lines)


def process_xml(xml_file: Path, processed_dir: Path, doc_title: str) -> int:
    """Iterates through an XML file, extracting and writing processed articles to disk."""
    tree = ET.parse(xml_file)
    root = tree.getroot()
    articles = root.findall(".//{*}article")

    processed_count = 0
    for article in articles:
        art_num, content = process_article(article, doc_title)
        if art_num and content:
            filename = processed_dir / f"art{art_num}.txt"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(content)
            processed_count += 1

    return processed_count
