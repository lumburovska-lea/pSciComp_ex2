import urllib.request
from pathlib import Path


def create_directories(*dirs):
    """Create one or more directories, including any missing parents."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {d}")


def download_data(data_url: str, raw_dir: Path) -> Path:
    """Download an XML file from *data_url* into *raw_dir*.

    Returns the path to the downloaded file. Skips the download if the
    file already exists.
    """
    raw_dir = Path(raw_dir)
    xml_filename = raw_dir / "obligationenrecht.xml"

    if xml_filename.exists():
        print(f"File already exists: {xml_filename}")
        return xml_filename

    print(f"Downloading from {data_url}...")
    try:
        urllib.request.urlretrieve(data_url, xml_filename)
        print(f"Downloaded to {xml_filename}")
        return xml_filename
    except Exception as e:
        print(f"Error downloading file: {e}")
        raise
