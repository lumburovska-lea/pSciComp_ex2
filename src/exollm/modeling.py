import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_model_and_tokenizer(
    model_id: str,
    model_revision: str,
    quant_cfg: dict,
    lora_cfg: dict,
    hf_cache_dir: str | None = None,
):
    """Load a quantized causal LM and inject LoRA adapters.

    Returns ``(model, tokenizer)`` where *model* is a PEFT-wrapped,
    4-bit-quantized base model ready for training.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=model_revision,
        cache_dir=hf_cache_dir,
    )
    tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = _DTYPE_MAP.get(
        quant_cfg["bnb_4bit_compute_dtype"], torch.bfloat16
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_double_quant=quant_cfg["bnb_4bit_double_quant"],
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        quantization_config=bnb_config,
        cache_dir=hf_cache_dir,
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
    )

    model = get_peft_model(model, lora_config)
    return model, tokenizer
