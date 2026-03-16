import os
import json
from pathlib import Path

from exollm import modeling, data, training


HF_CACHE_DIR = os.environ.get("HF_HOME")

CONFIG_PATH = Path(os.environ.get("CONFIG_FILE_TRAIN", "config/first_run.json"))

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

model_cfg = config["model"]
quant_cfg = config["quantization"]
lora_cfg = config["lora"]
data_cfg = config["data"]
train_cfg = config["training"]

PARQUET_PATH = Path(
    os.environ.get("PARQUET_PATH", data_cfg["parquet_path"])
)
ADAPTER_OUT_DIR = os.environ.get("ADAPTER_OUT_DIR", train_cfg["output_dir_base"])
train_cfg["output_dir_base"] = ADAPTER_OUT_DIR


if __name__ == "__main__":
    print("Starting QLoRA training...")
    print("-" * 60)

    model, tokenizer = modeling.load_model_and_tokenizer(
        model_id=model_cfg["model_id"],
        model_revision=model_cfg["revision"],
        quant_cfg=quant_cfg,
        lora_cfg=lora_cfg,
        hf_cache_dir=HF_CACHE_DIR,
    )

    tokenized_dataset = data.load_and_tokenize_dataset(
        parquet_path=PARQUET_PATH,
        tokenizer=tokenizer,
        max_length=data_cfg["max_length"],
        hf_cache_dir=HF_CACHE_DIR,
    )

    training.train(
        model=model,
        tokenizer=tokenizer,
        tokenized_dataset=tokenized_dataset,
        train_cfg=train_cfg,
        model_id=model_cfg["model_id"],
    )

    print("-" * 60)
    print("Training complete!")
