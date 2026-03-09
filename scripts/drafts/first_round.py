import json
import torch
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from datasets import load_dataset

# Load Configuration
# ###
CONFIG_PATH = Path("./config/first_run.json")
with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

# Extract configuration blocks
model_cfg = config["model"]
quant_cfg = config["quantization"]
lora_cfg = config["lora"]
data_cfg = config["data"]
train_cfg = config["training"]

MODEL_ID = model_cfg["model_id"]
# Extract the revision SHA
MODEL_REVISION = model_cfg["revision"]

# Type Mapping
# Compute dtype is mapped from string to native PyTorch dtype
dtype_mapping = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
compute_dtype = dtype_mapping.get(quant_cfg["bnb_4bit_compute_dtype"], torch.bfloat16)

# Perform the 4-bit transformation (the Q part of QLoRA)
# ###

# Tokenizer Initialization with Revision
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION
)
tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=quant_cfg["load_in_4bit"],
    bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
    bnb_4bit_double_quant=quant_cfg["bnb_4bit_double_quant"],
    bnb_4bit_compute_dtype=compute_dtype,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    quantization_config=bnb_config,
)

kb_model = prepare_model_for_kbit_training(model)

# LoRA
# ###

lora_config = LoraConfig(
    r=lora_cfg["r"],
    lora_alpha=lora_cfg["lora_alpha"],
    target_modules=lora_cfg["target_modules"],
    lora_dropout=lora_cfg["lora_dropout"],
    bias=lora_cfg["bias"],
    task_type=lora_cfg["task_type"],
)

kb_model = get_peft_model(kb_model, lora_config)

# Training data preparation
# ###

DATA_DIR = Path(data_cfg["data_dir"])

raw_dataset = load_dataset(
    "text",
    data_files=str(DATA_DIR / "*.txt"),
    split="train"
)

cleaned = raw_dataset.filter(
    lambda x: len(x['text'].strip()) > 0
)

def tokenize_fn(example, tokenizer):
    return tokenizer(
        example['text'],
        truncation=True,
        max_length=data_cfg["max_length"],
    )

tokenized_dataset = cleaned.map(
    tokenize_fn,
    batched=True,
    remove_columns=['text'],
    fn_kwargs={"tokenizer": tokenizer},
) 

tokenized_dataset.set_format(
    type="torch",
    columns=[
        "input_ids",
        "attention_mask"
    ],
)

# Training
# ###

MODEL_OUT_DIR = f"{train_cfg['output_dir_base']}{MODEL_ID.split('/')[-1]}"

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

data_collator = DataCollatorForLanguageModeling(
    tokenizer, mlm=False
)

class MemoryCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        max_memory = torch.cuda.max_memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved()
        print(f"Step {state.global_step}: Max allocated memory: {max_memory:.2f} GB")
        print(f"Reserved: {reserved / 1024**3:.2f} GB")

trainer = Trainer(
    model=kb_model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=data_collator,
    callbacks=[MemoryCallback(),],
)

torch.cuda.empty_cache()
trainer.train()

trainer.model.save_pretrained(f"{MODEL_OUT_DIR}/final_adapter")
tokenizer.save_pretrained(f"{MODEL_OUT_DIR}/final_adapter")
