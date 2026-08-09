"""
Main execution script for Topic 5 - Supervised Fine-Tuning (SFT) & Instruction Tuning.
"""

import os
import sys
import torch

from src.config import SFTConfig
from src.utils import set_seed, get_memory_usage, get_sft_concepts_summary
from src.dataset import (
    get_domain_dataset,
    format_chat_template,
    create_completion_data_collator,
)
from src.model import (
    load_tokenizer_and_base_model,
    create_sft_peft_config,
    setup_sft_peft_model,
    save_sft_adapter,
    load_sft_adapter_model,
)
from src.trainer import run_sft_training
from src.evaluator import run_sft_verification_payload


def run_sft_pipeline():
    os.environ["WANDB_DISABLED"] = "true"
    print(get_sft_concepts_summary())

    # 1. Configuration & Hyperparameters Setup
    config = SFTConfig()
    set_seed(config.seed)

    print(f"Device Initialized: {config.device}")
    print(f"Target Base Model: {config.model_id}")
    print(f"Output Directory: {config.output_dir}")
    print(f"Max Sequence Length: {config.max_seq_length}")
    print(f"Batch Size: {config.batch_size} | Grad Accumulation Steps: {config.gradient_accumulation_steps}\n")

    # 2. Prepare Domain-Specific Instruction Dataset
    print("--- 2. Preparing Domain-Specific Instruction Dataset ---")
    raw_dataset = get_domain_dataset()
    print(f"Loaded dataset with {len(raw_dataset)} prompt-response samples.")

    # 3. Initialize Tokenizer and Load Model with 4-bit QLoRA Quantization
    print("\n--- 3. Loading Tokenizer and Base Model ---")
    tokenizer, base_model = load_tokenizer_and_base_model(config)

    # 4. Configure PEFT LoRA Parameters & Setup Adapter Model
    print("\n--- 4. Configuring PEFT LoRA Parameters ---")
    peft_config = create_sft_peft_config(config)
    peft_model = setup_sft_peft_model(base_model, peft_config)

    # 5. Apply Chat Template Formatting Function
    print("\n--- 5. Formatting Dataset with Chat Template ---")
    formatted_dataset = raw_dataset.map(
        lambda batch: format_chat_template(batch, tokenizer),
        batched=True,
    )
    print(f"Sample formatted text:\n{formatted_dataset[0]['text'][:300]}...\n")

    # 6. Set up Completion-Only Data Collator
    print("--- 6. Setting up DataCollatorForCompletionOnlyLM ---")
    collator = create_completion_data_collator(
        tokenizer=tokenizer,
        response_template=config.response_template,
    )

    # 7 & 8 & 9. Training Arguments Configuration & SFTTrainer Execution
    print("\n--- 7-9. Initializing SFTTrainer & Executing Training ---")
    trainer, train_result = run_sft_training(
        model=peft_model,
        tokenizer=tokenizer,
        formatted_dataset=formatted_dataset,
        peft_config=peft_config,
        data_collator=collator,
        config=config,
    )

    # 10. Save Fine-Tuned Adapter Weights
    print("\n--- 10. Saving Fine-Tuned Adapter Weights ---")
    adapter_path = save_sft_adapter(peft_model, tokenizer, config.output_dir)

    # 11. Verification Payload Execution
    print("\n--- Verification: Qualitative Test Payload Evaluation ---")
    eval_tokenizer, reloaded_model = load_sft_adapter_model(
        base_model_id=config.model_id,
        adapter_path=adapter_path,
    )
    run_sft_verification_payload(
        model=reloaded_model,
        tokenizer=eval_tokenizer,
        max_new_tokens=128,
    )

    print("\n==========================================================")
    print(" SFT & INSTRUCTION TUNING PIPELINE EXECUTED SUCCESSFULLY!")
    print("==========================================================")


if __name__ == "__main__":
    run_sft_pipeline()
