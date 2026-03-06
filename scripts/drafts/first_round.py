# A first test-run of our project

# Do the imports
# ###
import torch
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
from datasets import (
    load_dataset,
)

# Perform the 4-bit transformation (the Q part of QLoRA)
# ###

# What model to use:

# MODEL_ID = "tiiuae/falcon-7b"
# MODEL_ID = "swiss-ai/Apertus-8B-Instruct-2509"
MODEL_ID = "swiss-ai/Apertus-8B-2509"

# Load tokenizer
# TODO: define this in a common location
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
)
# falcon does not have an explicit pad tokenizer
tokenizer.pad_token = tokenizer.eos_token

# 4-bit quantization
# TODO: define this in a common config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,  # quantize to
    bnb_4bit_quant_type="nf4",
    bnb_4bit_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,  # better for Ampere architecture
)

# Load original model with quantization
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",  # spread layers if you have multiple GPU's (sharding)
    quantization_config=bnb_config,
)

# # save/load it to disk
# temp_model_location = f"../../data/interim/q_model_{MODEL_ID}"
# temp_tk_location = f"../../data/interim/tokenizer_{MODEL_ID}"
# # save
# model.save_pretrained(temp_model_location)
# tokenizer.save_pretrained(temp_tk_location)
# # load
# model = AutoModel.from_pretrained(temp_model_location)
# tokenizer= AutoTokenizer.from_pretrained(temp_tk_location)


# preapre model for qlora
kb_model = prepare_model_for_kbit_training(model)
print(kb_model)

# LoRA
# ###

# Define LoRA config
lora_config = LoraConfig(
    r=8,  # define the rank of the matrices
    lora_alpha=32,
    target_modules=[
        # # Transformer falcon
        # "query_key_value",
        # "dense",
        # # # Falcon H1 packs Q/K/V/O (use `print(kb_model)` to see FalsonH1Attention 
        # Apertus 
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# inject the LoRA weights
kb_model = get_peft_model(kb_model, lora_config)

# Show some details
print(
    "Number of trainable parameters: "
    f"{sum(p.numel() for p in kb_model.parameters() if p.requires_grad)}"
)

# Training data perparation
# ###

# TODO: we need to combine this with the data fetching repo
# load dataset
DATA_DIR = "./data/interim"


# preprocessing (if needed)
raw_dataset = load_dataset(
    "text",
    # TODO: proper Path addition use pathlib
    data_files=f"{DATA_DIR}/*.txt",
    split="train"  # single split neede for fine-tuning
)

# # minimal cleanup
# def clean_example(example):
#     """Performs minimal cleaning tasks per example text.
#     """
#     # remove spaces
#     txt = example['text'].strip()
#     if txt:
#         return {"text": txt}
#     else:
#         return None
# 
# cleaned = raw_dataset.map(clean_example, batched=True)

cleaned = raw_dataset.filter(
    lambda x: len(x['text'].strip()) > 0
)


# tokenize (and truncate to context length)
def tokenize_fn(example, tokenizer):
    """
    """
    return tokenizer(
        example['text'],
        truncation=True,
        # padding=True,
        # # to reduce vram needs
        max_length=512,
        padding='max_length',
    )

tokenized_dataset = cleaned.map(
    tokenize_fn,
    batched=True,
    remove_columns=['text'],
    fn_kwargs={"tokenizer": tokenizer},  # pass the tokenizer
) 

# Set it to the proper format for torch
tokenized_dataset.set_format(
    type="torch",
    columns=[
        "input_ids",
        "attention_mask"
    ],
)

# Training
# ###

# where to store the model
MODEL_OUT_DIR = f"./data/final/qlora_{MODEL_ID}"

# define sensible arguments
training_args = TrainingArguments(
    output_dir=MODEL_OUT_DIR,
    # adapt this to make it fit on device
    per_device_train_batch_size=8,
    # multiplies the batch size to get effective batch size
    gradient_accumulation_steps=4,
    # somewhat arbitrary values for now
    num_train_epochs=3,
    learning_rate=1e-4,
    fp16=True,
    # use mixed-precision for lora
    # optim="adamw_torch",
    optim="paged_adamw_32bit",  # Preventig out of memory with paged optimization
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
    # we skip evaluation - add if we split for development
    eval_strategy="no",
    dataloader_num_workers=2,
    # wandb/MLflwo - we do not use here
    report_to='none',
    gradient_checkpointing=True,
)

data_collator = DataCollatorForLanguageModeling(
    # mlm=False since predicting text tokens not masked lm
    tokenizer, mlm=False
)
class MemoryCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        max_memory = torch.cuda.max_memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved()    # Reserved by PyTorch's allocator
        print(f"Step {state.global_step}: Max allocated memory: {max_memory:.2f} GB")
        print(f"Reserved: {reserved / 1024**3:.2f} GB")

    def on_evaluate(self, args, state, control, **kwargs):
        max_memory = torch.cuda.max_memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved()    # Reserved by PyTorch's allocator
        print(f"Step {state.global_step}: Max allocated memory: {max_memory:.2f} GB")
        print(f"Reserved: {reserved / 1024**3:.2f} GB")
                            
# Instantiate training object
trainer = Trainer(
    model=kb_model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=data_collator,
    callbacks=[MemoryCallback(),],
)

# clean cache 
torch.cuda.empty_cache()
# Launch training
print("Starting training...")
trainer.train()

# # Save the adapter (not the full model, just the LoRA weights)
trainer.model.save_pretrained(f"{MODEL_OUT_DIR}/final_adapter")
tokenizer.save_pretrained(f"{MODEL_OUT_DIR}/final_adapter")

# launch training (save the adapter)

