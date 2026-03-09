#!/usr/bin/env python3
"""
Executes comparative inference between a base foundational model and
a LoRA-adapted model.
"""

from exollm.model import load_base_model_for_inference, attach_adapter
from exollm.generation import generate_sequence


def main() -> None:
    model_id = "swiss-ai/Apertus-8B-2509"
    # TODO: Use env for this!
    adapter_path = f"./data/final/qlora_{model_id.split('/')[-1]}/final_adapter"
    prompt = "Also Obligation bezeichnet man"

    print(f"Loading base model: {model_id}...")
    model, tokenizer = load_base_model_for_inference(model_id)

    print("\n" + "=" * 50)
    print("TEST 1: Base Model (No Adapter)")
    print("=" * 50)

    response_base = generate_sequence(model, tokenizer, prompt)
    print(f"PROMPT: {prompt}")
    print(f"RESPONSE:\n{response_base}")

    print("\n" + "=" * 50)
    print("TEST 2: Fine-Tuned Model (With Adapter)")
    print("=" * 50)

    model = attach_adapter(model, adapter_path)

    response_tuned = generate_sequence(model, tokenizer, prompt)
    print(f"PROMPT: {prompt}")
    print(f"RESPONSE:\n{response_tuned}")
    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
