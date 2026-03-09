from datasets import load_dataset
from pathlib import Path

# The directory containing the fragmented .txt files is defined.
DATA_DIR = Path("./data/interim")

# The fragmented files are aggregated into a unified Arrow dataset in RAM.
raw_dataset = load_dataset(
    "text",
    data_files=str(DATA_DIR / "*.txt"),
    split="train"
)

# The unified dataset is serialized to disk in the optimized Parquet format.
PARQUET_OUT_PATH = Path("./data/processed/obligationenrecht_corpus.parquet")
raw_dataset.to_parquet(PARQUET_OUT_PATH)
