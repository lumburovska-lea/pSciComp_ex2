import urllib.request
from pathlib import Path


def download_file(url: str, output_path: Path) -> Path:
    """Retrieves a file from a specified URL if it does not already exist."""
    if output_path.exists():
        return output_path

    urllib.request.urlretrieve(url, output_path)
    return output_path
