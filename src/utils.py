"""
Utility functions for Topic 5 - Supervised Fine-Tuning (SFT) & Instruction Tuning.
"""

import os
import random
import numpy as np
import torch
from typing import Dict, Any


def set_seed(seed: int = 42) -> None:
    """Set random seed across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_memory_usage() -> Dict[str, float]:
    """Retrieve memory usage metrics for GPU if CUDA is available."""
    metrics = {}
    if torch.cuda.is_available():
        metrics["allocated_gb"] = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
        metrics["reserved_gb"] = round(torch.cuda.memory_reserved() / (1024 ** 3), 2)
        metrics["max_allocated_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    else:
        metrics["allocated_gb"] = 0.0
        metrics["reserved_gb"] = 0.0
        metrics["max_allocated_gb"] = 0.0
    return metrics


def visualize_token_masking(tokenizer: Any, input_ids: torch.Tensor, labels: torch.Tensor) -> str:
    """
    Generate a human-readable visualization comparing input tokens and loss masking labels.
    Masked tokens (-100) are indicated with [MASKED], while loss-calculated response tokens are shown.
    """
    tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze().tolist())
    label_list = labels.squeeze().tolist()
    
    output_lines = ["--- Token Loss Masking Visualization ---"]
    for idx, (token, label) in enumerate(zip(tokens, label_list)):
        mask_status = "[MASKED (-100)]" if label == -100 else f"[LABEL: {label}]"
        output_lines.append(f"Token {idx:03d} | {token:<20} | {mask_status}")
    
    return "\n".join(output_lines)


def get_sft_concepts_summary() -> str:
    """Return key architectural notes on SFT, Chat Templates, and Completion-Only Masking."""
    return """
======================================================================
  TOPIC 5: SUPERVISED FINE-TUNING (SFT) & INSTRUCTION TUNING
======================================================================
1. Instruction Tuning vs Pre-training:
   - Pre-training: Optimizes next-token prediction across raw web text.
   - SFT: Restricts loss calculation to structured instruction-response pairs.

2. Chat Template Standard:
   - System: Persona and operational directives.
   - User: Instruction/query context.
   - Assistant: Target generation response.

3. Completion-Only Token Masking:
   - System & User tokens receive label -100 (PyTorch ignore_index).
   - Only Assistant tokens trigger gradient backpropagation during training.
======================================================================
"""
