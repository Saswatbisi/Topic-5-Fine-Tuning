"""
SFTTrainer training loop configuration and execution for Topic 5.
"""

import os
import torch
from typing import Tuple, Any
from transformers import TrainingArguments, Trainer
try:
    from trl import SFTTrainer
except ImportError:
    SFTTrainer = None

from src.config import SFTConfig


def run_sft_training(
    model: Any,
    tokenizer: Any,
    formatted_dataset: Any,
    peft_config: Any,
    data_collator: Any,
    config: SFTConfig,
) -> Tuple[Any, Any]:
    """
    Configure TrainingArguments and execute SFTTrainer / Trainer fine-tuning loop.
    """
    is_cuda = torch.cuda.is_available()
    is_bf16 = is_cuda and torch.cuda.is_bf16_supported()

    # Pre-tokenize dataset to ensure input_ids/attention_mask are present
    from src.dataset import tokenize_formatted_dataset
    tokenized_dataset = tokenize_formatted_dataset(
        formatted_dataset,
        tokenizer,
        max_seq_length=config.max_seq_length,
    )

    is_peft_model = hasattr(model, "peft_config") or hasattr(model, "active_adapter")
    sft_peft_config = None if is_peft_model else peft_config

    if SFTTrainer is not None:
        try:
            from trl import SFTConfig as TRLSFTConfig
            sft_args = TRLSFTConfig(
                output_dir=config.output_dir,
                per_device_train_batch_size=config.batch_size,
                gradient_accumulation_steps=config.gradient_accumulation_steps,
                learning_rate=config.learning_rate,
                logging_steps=config.logging_steps,
                num_train_epochs=config.epochs,
                max_seq_length=config.max_seq_length,
                dataset_text_field="text",
                save_strategy="epoch",
                report_to="none",
                use_cpu=not is_cuda,
                remove_unused_columns=False,
            )
            trainer = SFTTrainer(
                model=model,
                train_dataset=formatted_dataset,
                peft_config=sft_peft_config,
                data_collator=data_collator,
                args=sft_args,
            )
            print("Starting Supervised Fine-Tuning (SFT) with trl SFTTrainer...")
            train_result = trainer.train()
            return trainer, train_result
        except Exception as e1:
            try:
                training_args = TrainingArguments(
                    output_dir=config.output_dir,
                    per_device_train_batch_size=config.batch_size,
                    gradient_accumulation_steps=config.gradient_accumulation_steps,
                    learning_rate=config.learning_rate,
                    logging_steps=config.logging_steps,
                    num_train_epochs=config.epochs,
                    max_grad_norm=0.3,
                    lr_scheduler_type="cosine",
                    fp16=is_cuda and not is_bf16,
                    bf16=is_bf16,
                    save_strategy="epoch",
                    report_to="none",
                    use_cpu=not is_cuda,
                    remove_unused_columns=False,
                )
                trainer = SFTTrainer(
                    model=model,
                    train_dataset=formatted_dataset,
                    peft_config=sft_peft_config,
                    data_collator=data_collator,
                    args=training_args,
                )
                print("Starting Supervised Fine-Tuning (SFT) with trl SFTTrainer...")
                train_result = trainer.train()
                return trainer, train_result
            except Exception as e2:
                print(f"[Warning] SFTTrainer execution encountered exception ({e2}). Falling back to standard Trainer.")

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        logging_steps=config.logging_steps,
        num_train_epochs=config.epochs,
        max_grad_norm=0.3,
        lr_scheduler_type="cosine",
        fp16=is_cuda and not is_bf16,
        bf16=is_bf16,
        save_strategy="epoch",
        report_to="none",
        use_cpu=not is_cuda,
        remove_unused_columns=False,
    )

    # Fallback standard Hugging Face Trainer with tokenized dataset
    trainer = Trainer(
        model=model,
        train_dataset=tokenized_dataset,
        args=training_args,
        data_collator=data_collator,
    )
    print("Starting Fine-Tuning with Hugging Face Trainer...")
    train_result = trainer.train()
    return trainer, train_result
