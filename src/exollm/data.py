from pathlib import Path
from datasets import load_dataset
from transformers import DataCollatorForLanguageModeling
from typing import Dict, Any


def prepare_dataset(
    data_dir: Path,
    data_cfg: Dict[str, Any],
    tokenizer: Any,
    cache_dir: str
) -> Any:
    """
    Ingests, filters, and tokenizes columnar data sequences into tensor format.
    """
    raw_dataset = load_dataset(
        "text",
        data_files=str(DATA_DIR / "*.txt"),
        # "parquet",
        # data_files=str(data_dir / "*.parquet"),
        split="train",
        cache_dir=cache_dir
    )

    cleaned_dataset = raw_dataset.filter(lambda x: len(x['text'].strip()) > 0)

    def tokenize_fn(example):
        return tokenizer(
            example['text'],
            truncation=True,
            max_length=data_cfg["max_length"],
        )

    tokenized_dataset = cleaned_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=['text']
    )

    tokenized_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask"],
    )

    return tokenized_dataset


def get_data_collator(tokenizer: Any) -> DataCollatorForLanguageModeling:
    """Instantiates the data collator for causal language modeling."""
    return DataCollatorForLanguageModeling(tokenizer, mlm=False)
