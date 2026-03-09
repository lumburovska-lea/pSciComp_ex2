import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from typing import Dict, Any, Tuple


def initialize_model_and_tokenizer(
    model_cfg: Dict[str, Any],
    quant_cfg: Dict[str, Any],
    lora_cfg: Dict[str, Any],
    cache_dir: str
) -> Tuple[Any, Any]:
    """Instantiates the foundational language model and tokenizer.

    We use quantization and low-rank adaptation.
    """
    model_id = model_cfg["model_id"]
    revision = model_cfg["revision"]

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=cache_dir
    )
    tokenizer.pad_token = tokenizer.eos_token

    dtype_mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    compute_dtype = dtype_mapping.get(quant_cfg["bnb_4bit_compute_dtype"],
                                      torch.bfloat16)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_double_quant=quant_cfg["bnb_4bit_double_quant"],
        bnb_4bit_compute_dtype=compute_dtype,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        quantization_config=bnb_config,
        cache_dir=cache_dir
    )
    base_model = prepare_model_for_kbit_training(base_model)

    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
    )

    peft_model = get_peft_model(base_model, lora_config)
    return peft_model, tokenizer
