"""
Configuration dataclasses for Topic 5 - Supervised Fine-Tuning (SFT) & Instruction Tuning.
"""

import torch
from dataclasses import dataclass, field
from typing import List


@dataclass
class SFTConfig:
    """
    Configuration parameters for QLoRA Supervised Fine-Tuning (SFT) pipeline.
    """
    # Model & Tokenizer settings
    model_id: str = "unsloth/llama-3-8b-Instruct-bnb-4bit"
    fallback_model_id: str = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    output_dir: str = "./sft_domain_output"
    
    # Sequence & Batch settings
    max_seq_length: int = 2048
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    epochs: int = 1
    warmup_ratio: float = 0.03
    logging_steps: int = 1
    seed: int = 42
    
    # Quantization & Efficiency
    use_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    
    # PEFT LoRA Configuration Parameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    
    # Chat Template & Data Collator settings
    response_template: str = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"
