from pathlib import Path
from datasets import Dataset, load_dataset


def txt_to_parquet(txt_dir: str | Path, parquet_path: str | Path) -> None:
    """Aggregate .txt files in *txt_dir* into a single Parquet file.

    Each file becomes one row in the ``text`` column (i.e. one article per
    row). The output directory is created automatically if it does not exist.
    """
    txt_dir = Path(txt_dir)
    parquet_path = Path(parquet_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    texts = [p.read_text(encoding="utf-8") for p in sorted(txt_dir.glob("*.txt"))]
    dataset = Dataset.from_dict({"text": texts})

    dataset.to_parquet(str(parquet_path))
    print(f"Parquet dataset written to {parquet_path} ({len(dataset)} rows)")


def load_and_tokenize_dataset(
    parquet_path: str | Path,
    tokenizer,
    max_length: int,
    hf_cache_dir: str | None = None,
):
    """Load a Parquet corpus file, filter empties, and tokenize.

    Returns a tokenized HuggingFace dataset with PyTorch tensor format.
    """
    raw_dataset = load_dataset(
        "parquet",
        data_files=str(parquet_path),
        split="train",
        cache_dir=hf_cache_dir,
    )

    cleaned = raw_dataset.filter(lambda x: len(x["text"].strip()) > 0)

    def tokenize_fn(example, tokenizer):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=max_length,
        )

    tokenized = cleaned.map(
        tokenize_fn,
        batched=True,
        remove_columns=["text"],
        fn_kwargs={"tokenizer": tokenizer},
    )

    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])
    return tokenized
