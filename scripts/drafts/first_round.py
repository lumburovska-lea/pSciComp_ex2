# The operating system interface is imported for environment variable access.
import os

# The JSON serialization library is imported for configuration parsing.
import json

# The PyTorch framework is imported for tensor operations and execution.
import torch

# The Path object is imported for filesystem path manipulations.
from pathlib import Path

# Required components from the transformer architecture library are
# imported.
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback,
)

# Parameter-efficient fine-tuning components are imported.
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# The dataset ingestion function is imported.
from datasets import load_dataset

# The specific caching directory is extracted from the OS environment.
HF_CACHE_DIR = os.environ.get("HF_HOME")

# The file path for the configuration schema is defined via environment.
# A fallback to the local config path is maintained.
CONFIG_PATH = Path(os.environ.get("CONFIG_FILE_TRAIN",
                                  "config/first_run.json"))

# The configuration file is opened and parsed into a dictionary.
with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

# The specific configuration domains are extracted into local variables.
model_cfg = config["model"]
quant_cfg = config["quantization"]
lora_cfg = config["lora"]
data_cfg = config["data"]
train_cfg = config["training"]

# The model identifier is extracted from the configuration.
MODEL_ID = model_cfg["model_id"]

# The explicit repository revision SHA is extracted.
MODEL_REVISION = model_cfg["revision"]

# A mapping dictionary for PyTorch datatypes is defined.
dtype_mapping = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

# The compute datatype is resolved using the mapping dictionary,
# defaulting to bfloat16 if unspecified.
compute_dtype = dtype_mapping.get(
    quant_cfg["bnb_4bit_compute_dtype"], 
    torch.bfloat16
)

# The tokenizer is instantiated using the exact repository revision.
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    cache_dir=HF_CACHE_DIR
)

# The padding token is assigned the identical scalar value as the
# end-of-sequence token.
tokenizer.pad_token = tokenizer.eos_token

# The 4-bit quantization parameters are configured.
bnb_config = BitsAndBytesConfig(
    load_in_4bit=quant_cfg["load_in_4bit"],
    bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
    bnb_4bit_double_quant=quant_cfg["bnb_4bit_double_quant"],
    bnb_4bit_compute_dtype=compute_dtype,
)

# The foundational language model is loaded with quantization applied.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    quantization_config=bnb_config,
    cache_dir=HF_CACHE_DIR
)

# The model weights are structurally prepared for low-bit training.
kb_model = prepare_model_for_kbit_training(model)

# Low-Rank Adaptation parameters are configured.
lora_config = LoraConfig(
    r=lora_cfg["r"],
    lora_alpha=lora_cfg["lora_alpha"],
    target_modules=lora_cfg["target_modules"],
    lora_dropout=lora_cfg["lora_dropout"],
    bias=lora_cfg["bias"],
    task_type=lora_cfg["task_type"],
)

# LoRA adapters are injected into the quantized base model.
kb_model = get_peft_model(kb_model, lora_config)

# The directory containing the Parquet data is instantiated as a Path.
# It is prioritized from the environment, falling back to config.
DATA_DIR = Path(os.environ.get("DATA_DIR", data_cfg["data_dir"]))

# The columnar Parquet dataset is loaded from the specified directory.
# The format identifier is strictly set to "parquet".
raw_dataset = load_dataset(
    "text",
    data_files=str(DATA_DIR / "*.txt"),
    split="train",
    cache_dir=HF_CACHE_DIR
)

# Empty sequences are filtered and removed from the dataset.
cleaned = raw_dataset.filter(
    lambda x: len(x['text'].strip()) > 0
)


# A tokenization function applying sequence truncation is defined.
def tokenize_fn(example, tokenizer):
    return tokenizer(
        example['text'],
        truncation=True,
        max_length=data_cfg["max_length"],
    )


# The tokenization function is mapped across the dataset in batches.
tokenized_dataset = cleaned.map(
    tokenize_fn,
    batched=True,
    remove_columns=['text'],
    fn_kwargs={"tokenizer": tokenizer},
)

# The dataset format is converted to PyTorch tensors.
tokenized_dataset.set_format(
    type="torch",
    columns=[
        "input_ids",
        "attention_mask"
    ],
)

# The output directory path is dynamically constructed.
# It is prioritized from the environment, falling back to config.
out_base = os.environ.get("ADAPTER_OUT_DIR", train_cfg['output_dir_base'])
MODEL_OUT_DIR = f"{out_base}/{MODEL_ID.split('/')[-1]}"

# The hyperparameter arguments for the training loop are defined.
training_args = TrainingArguments(
    output_dir=MODEL_OUT_DIR,
    per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
    gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
    num_train_epochs=train_cfg["num_train_epochs"],
    learning_rate=train_cfg["learning_rate"],
    bf16=train_cfg["bf16"],
    optim=train_cfg["optim"],
    logging_steps=train_cfg["logging_steps"],
    save_steps=train_cfg["save_steps"],
    save_total_limit=train_cfg["save_total_limit"],
    eval_strategy=train_cfg["eval_strategy"],
    dataloader_num_workers=train_cfg["dataloader_num_workers"],
    report_to=train_cfg["report_to"],
    gradient_checkpointing=train_cfg["gradient_checkpointing"],
    seed=train_cfg["seed"],
    data_seed=train_cfg["data_seed"],
)

# A data collator for causal language modeling is initialized.
data_collator = DataCollatorForLanguageModeling(
    tokenizer, mlm=False
)


# A callback class for monitoring GPU memory allocation is defined.
class MemoryCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        # Maximum allocated memory is calculated in gigabytes.
        max_memory = torch.cuda.max_memory_allocated() / 1024**3
        # Reserved memory is calculated in gigabytes.
        reserved = torch.cuda.memory_reserved()
        # The memory statistics are output to standard out.
        print(f"Step {state.global_step}: Max alloc: {max_memory:.2f} GB")
        print(f"Reserved: {reserved / 1024**3:.2f} GB")


# The Trainer object is instantiated with the model, data, and arguments.
trainer = Trainer(
    model=kb_model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=data_collator,
    callbacks=[MemoryCallback(),],
)

# The CUDA memory cache is cleared prior to training execution.
torch.cuda.empty_cache()

# The iterative optimization loop is initiated.
trainer.train()

# The optimized adapter weights are saved to the persistent storage.
trainer.model.save_pretrained(f"{MODEL_OUT_DIR}/final_adapter")

# The tokenizer configuration is saved alongside the adapter weights.
tokenizer.save_pretrained(f"{MODEL_OUT_DIR}/final_adapter")
