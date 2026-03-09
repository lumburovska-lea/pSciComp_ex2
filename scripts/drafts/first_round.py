import os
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

import urllib.request
from pathlib import Path
import xml.etree.ElementTree as ET


# ###
# Fetching Data
# ###

# Load Env & Config
# ###
RAW_DIR = Path(os.environ.get("DATA_RAW_DIR", "./data/raw"))
PROCESSED_DIR = Path(os.environ.get("DATA_DIR", "./data/interim"))
CONFIG_FILE = Path(os.environ.get('CONFIG_FILE_FETCH',
                                  "./config/fetch_data.json"))

if not CONFIG_FILE.exists():
    raise FileNotFoundError(f"Configuration file not found at {CONFIG_FILE}")

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    config = json.load(f)

DATA_URL = config["source"]["data_url"]
DOCUMENT_TITLE = config["metadata"]["document_title"]


def create_directories():
    """Create necessary directories if they don't exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Created directories: {RAW_DIR}, {PROCESSED_DIR}")


def download_data():
    """Download the XML file from the specified endpoint."""
    xml_filename = RAW_DIR / "obligationenrecht.xml"

    if xml_filename.exists():
        print(f"File already exists: {xml_filename}")
        return xml_filename

    print(f"Downloading from {DATA_URL}...")
    try:
        urllib.request.urlretrieve(DATA_URL, xml_filename)
        print(f"Downloaded to {xml_filename}")
        return xml_filename
    except Exception as e:
        print(f"Error downloading file: {e}")
        raise


def extract_text_content(element):
    """Recursively extract all text content from an XML element."""
    texts = []

    if element.text:
        texts.append(element.text.strip())

    for child in element:
        child_text = extract_text_content(child)
        if child_text:
            texts.append(child_text)

        if child.tail:
            texts.append(child.tail.strip())

    return " ".join(filter(None, texts))


def extract_article_number(article_element):
    """Extract the article number from an article element."""
    num_element = article_element.find("{*}num")
    if num_element is not None:
        texts = []

        if num_element.text:
            texts.append(num_element.text.strip())

        for child in num_element:
            if not child.tag.endswith('authorialNote'):
                child_text = extract_text_content(child)
                if child_text:
                    texts.append(child_text)

                if child.tail:
                    texts.append(child.tail.strip())

        text = " ".join(filter(None, texts))
        art_num = text.replace("Art.", "").strip()
        return art_num
    return None


def extract_article_title(article_element):
    """Extract the article title (heading) from an article element."""
    heading_element = article_element.find("{*}heading")
    if heading_element is not None:
        return extract_text_content(heading_element)
    return None


def process_article(article_element, doc_title):
    """
    Process a single article element and format it to the specified template.
    """
    art_num = extract_article_number(article_element)
    if not art_num:
        return None, None

    art_title = extract_article_title(article_element)

    lines = []
    # Context Header
    lines.append(doc_title)
    if art_title:
        lines.append(f"Artikel {art_num}: {art_title}")
    else:
        lines.append(f"Artikel {art_num}")

    lines.append("")

    # Body Content
    paragraphs = article_element.findall(".//{*}paragraph")
    for para in paragraphs:
        para_num_elem = para.find("{*}num")
        para_num = para_num_elem.text if para_num_elem is not None else ""

        content_elem = para.find("{*}content")
        if content_elem is not None:
            content_text = extract_text_content(content_elem)
            if content_text:
                lines.append(f"({para_num}) {content_text}")
                lines.append("")

    # Sequence Termination
    lines.append("<|endoftext|>")

    return art_num, "\n".join(lines)


def process_xml(xml_file):
    """Process the XML file and extract all articles."""
    print(f"Processing {xml_file}...")

    tree = ET.parse(xml_file)
    root = tree.getroot()

    articles = root.findall(".//{*}article")
    print(f"Found {len(articles)} articles")

    processed_count = 0
    for article in articles:
        art_num, content = process_article(article, DOCUMENT_TITLE)

        if art_num and content:
            filename = PROCESSED_DIR / f"art{art_num}.txt"

            with open(filename, "w", encoding="utf-8") as f:
                f.write(content)

            processed_count += 1
            if processed_count % 50 == 0:
                print(f"Processed {processed_count} articles...")

    print(f"Successfully processed {processed_count} articles to {PROCESSED_DIR}")


"""Execution block for data fetching."""
print("Starting preprocessing pipeline...")
print("-" * 60)

create_directories()
xml_file = download_data()
process_xml(xml_file)

print("-" * 60)
print("Preprocessing complete!")


# ###
# LLM QLoRA Training
# ###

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
