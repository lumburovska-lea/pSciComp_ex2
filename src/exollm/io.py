from pathlib import Path


def create_directories(*directories: Path) -> None:
    """Ensures existence of required directory structures."""
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
