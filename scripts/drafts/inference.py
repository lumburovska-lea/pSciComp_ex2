import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    # BitsAndBytesConfig
)
from peft import PeftModel

MODEL_ID = "swiss-ai/Apertus-8B-2509"
ADAPTER_PATH = f"./data/final/qlora_{MODEL_ID}/final_adapter" 

# What we want to ask the base model and the fine-tuned model
PROMPT = "Also Obligation bezeichnet man"

print(f"Loading base model: {MODEL_ID}...")

# # quantization config (must match training)
# # TODO: define this in a common config
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.bfloat16,
#     bnb_4bit_use_double_quant=True,
# )

# Load tokenizer
# TODO: define this in a common location
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

# now we Load base model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    # quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,  # native Ampere format
    device_map="auto",
)

# helper function to prepare the input
def generate_text(model, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        output_tokens = model.generate(
            **inputs, 
            max_new_tokens=50, 
            do_sample=True, 
            temperature=0.7, 
            top_p=0.9, 
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(output_tokens[0], skip_special_tokens=True)

# --- Inference: WITHOUT Adapter ---
print("\n" + "="*50)
print("TEST 1: Base Model (No Adapter)")
print("="*50)
response_base = generate_text(model, PROMPT)
print(f"PROMPT: {PROMPT}")
print(f"RESPONSE:\n{response_base}")

# --- Inference: WITH Adapter ---
print("\n" + "="*50)
print("TEST 2: Fine-Tuned Model (With Adapter)")
print("="*50)

# Load the adapter and attach it to the base model
# will not reload the base model weights, just adds the small LoRA layers
model = PeftModel.from_pretrained(model, ADAPTER_PATH)

response_tuned = generate_text(model, PROMPT)
print(f"PROMPT: {PROMPT}")
print(f"RESPONSE:\n{response_tuned}")

print("\n" + "="*50)
