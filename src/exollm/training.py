import torch
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback,
)


class MemoryCallback(TrainerCallback):
    """Log GPU memory usage after every optimisation step."""

    def on_step_end(self, args, state, control, **kwargs):
        max_memory = torch.cuda.max_memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"Step {state.global_step}: Max alloc: {max_memory:.2f} GB")
        print(f"Reserved: {reserved:.2f} GB")


def train(
    model,
    tokenizer,
    tokenized_dataset,
    train_cfg: dict,
    model_id: str,
):
    """Run the QLoRA training loop and save the final adapter.

    The output directory is constructed as
    ``{train_cfg['output_dir_base']}/{model_name}``.
    """
    model_name = model_id.split("/")[-1]
    output_dir = f"{train_cfg['output_dir_base']}/{model_name}"

    training_args = TrainingArguments(
        output_dir=output_dir,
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

    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        train_dataset=tokenized_dataset,
        args=training_args,
        data_collator=data_collator,
        callbacks=[MemoryCallback()],
    )

    torch.cuda.empty_cache()
    trainer.train()

    adapter_path = f"{output_dir}/final_adapter"
    trainer.model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"Adapter saved to {adapter_path}")
