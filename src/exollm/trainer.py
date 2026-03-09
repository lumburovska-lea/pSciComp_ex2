import torch
from transformers import TrainingArguments, Trainer, TrainerCallback
from typing import Dict, Any


class MemoryCallback(TrainerCallback):
    """
    Monitors and outputs hardware memory allocation metrics during optimization
    """

    def on_step_end(self, args, state, control, **kwargs):
        max_memory = torch.cuda.max_memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"Step {state.global_step}: Max alloc: {max_memory:.2f} GB")
        print(f"Reserved: {reserved:.2f} GB")


def execute_training(
    model: Any,
    dataset: Any,
    data_collator: Any,
    train_cfg: Dict[str, Any],
    output_dir: str
) -> Trainer:
    """
    Configures deterministic hyperparameters and executes the optimization loop
    """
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

    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        data_collator=data_collator,
        callbacks=[MemoryCallback()],
    )

    torch.cuda.empty_cache()
    trainer.train()
    return trainer
