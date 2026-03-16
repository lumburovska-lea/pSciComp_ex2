import xml.etree.ElementTree as ET
from pathlib import Path


def extract_text_content(element) -> str:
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


def extract_article_number(article_element) -> str | None:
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
        return text.replace("Art.", "").strip()
    return None


def extract_article_title(article_element) -> str | None:
    """Extract the article title (heading) from an article element."""
    heading_element = article_element.find("{*}heading")
    if heading_element is not None:
        return extract_text_content(heading_element)
    return None


def process_article(article_element, doc_title: str) -> tuple[str | None, str | None]:
    """Format a single article element into a plain-text training sample."""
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

    for para in article_element.findall(".//{*}paragraph"):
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


def process_xml(xml_file: Path, doc_title: str, output_dir: Path) -> int:
    """Parse *xml_file*, extract all articles, write one .txt per article.

    Returns the number of articles written.
    """
    xml_file = Path(xml_file)
    output_dir = Path(output_dir)
    print(f"Processing {xml_file}...")

    root = ET.parse(xml_file).getroot()
    articles = root.findall(".//{*}article")
    print(f"Found {len(articles)} articles")

    processed_count = 0
    for article in articles:
        art_num, content = process_article(article, doc_title)
        if art_num and content:
            (output_dir / f"art{art_num}.txt").write_text(content, encoding="utf-8")
            processed_count += 1
            if processed_count % 50 == 0:
                print(f"Processed {processed_count} articles...")

    print(f"Successfully processed {processed_count} articles to {output_dir}")
    return processed_count
