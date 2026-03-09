#!/usr/bin/env python3
"""
Executes parameter-efficient fine-tuning of a foundational language model.
"""
import os
from pathlib import Path

from exollm.config import load_config
from exollm.model import initialize_model_and_tokenizer
from exollm.data import prepare_dataset, get_data_collator
from exollm.trainer import execute_training


def main() -> None:
    """
    Orchestrates model initialization, data preparation, and training sequences
    """
    hf_cache_dir = os.environ.get("HF_HOME")
    config_path = Path(os.environ.get("CONFIG_FILE_TRAIN",
                                      "config/first_run.json"))

    config = load_config(config_path)
    model_cfg = config["model"]
    quant_cfg = config["quantization"]
    lora_cfg = config["lora"]
    data_cfg = config["data"]
    train_cfg = config["training"]

    model, tokenizer = initialize_model_and_tokenizer(
        model_cfg, quant_cfg, lora_cfg, hf_cache_dir
    )

    data_dir = Path(os.environ.get("DATA_DIR", data_cfg["data_dir"]))
    dataset = prepare_dataset(data_dir, data_cfg, tokenizer, hf_cache_dir)
    data_collator = get_data_collator(tokenizer)

    model_id = model_cfg["model_id"]
    out_base = os.environ.get("ADAPTER_OUT_DIR", train_cfg['output_dir_base'])
    model_out_dir = f"{out_base}/{model_id.split('/')[-1]}"

    trainer = execute_training(
        model, dataset, data_collator, train_cfg, model_out_dir
    )

    trainer.model.save_pretrained(f"{model_out_dir}/final_adapter")
    tokenizer.save_pretrained(f"{model_out_dir}/final_adapter")


if __name__ == "__main__":
    main()
