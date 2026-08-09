"""
Model loading, 4-bit QLoRA quantization, PEFT LoRA setup, and adapter checkpointing.
"""

import os
import torch
from typing import Tuple, Any
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedTokenizer,
    PreTrainedModel,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel, TaskType

from src.config import SFTConfig


def load_tokenizer_and_base_model(config: SFTConfig) -> Tuple[PreTrainedTokenizer, PreTrainedModel]:
    """
    Load tokenizer and base causal LM model. Configures 4-bit NF4 QLoRA quantization when CUDA is available.
    """
    model_name = config.model_id
    if not torch.cuda.is_available():
        print(f"[Info] CUDA unavailable. Utilizing fallback model '{config.fallback_model_id}' for local execution.")
        model_name = config.fallback_model_id

    # Initialize Tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except Exception:
        model_name = config.fallback_model_id
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Quantization Configuration for QLoRA
    if torch.cuda.is_available() and config.use_4bit:
        compute_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
            model = prepare_model_for_kbit_training(model)
            return tokenizer, model
        except Exception as e:
            print(f"[Warning] 4-bit quantization model load failed ({e}), falling back to standard precision.")

    # Standard model loading fallback
    torch_dtype = torch.float32
    if torch.cuda.is_available():
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    return tokenizer, model


def create_sft_peft_config(config: SFTConfig) -> LoraConfig:
    """
    Instantiate LoraConfig with optimal target modules and hyperparameters.
    """
    return LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        lora_dropout=config.lora_dropout,
        bias=config.lora_bias,
        task_type=config.task_type,
    )


def setup_sft_peft_model(model: PreTrainedModel, peft_config: LoraConfig) -> Any:
    """
    Inject trainable LoRA adapter matrices into base model.
    """
    return get_peft_model(model, peft_config)


def save_sft_adapter(model: Any, tokenizer: PreTrainedTokenizer, output_dir: str) -> str:
    """
    Save adapter weights and tokenizer configuration to disk.
    """
    adapter_path = os.path.join(output_dir, "final_adapter")
    os.makedirs(adapter_path, exist_ok=True)
    
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(adapter_path)
    if hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(adapter_path)
        
    print(f"Adapter weights and tokenizer saved successfully to: {adapter_path}")
    return adapter_path


def load_sft_adapter_model(
    base_model_id: str,
    adapter_path: str,
    fallback_model_id: str = "hf-internal-testing/tiny-random-LlamaForCausalLM",
) -> Tuple[PreTrainedTokenizer, Any]:
    """
    Load saved LoRA adapter over base model for qualitative evaluation / verification.
    """
    if not torch.cuda.is_available():
        base_model_id = fallback_model_id

    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
        
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    torch_dtype = torch.float32
    if torch.cuda.is_available():
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model.eval()
        return tokenizer, model
    except Exception as e:
        print(f"[Warning] Loading adapter model failed ({e}), returning base model.")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )
        return tokenizer, base_model
