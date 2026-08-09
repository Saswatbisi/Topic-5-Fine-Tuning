"""
Dataset preparation, chat template formatting, and token loss masking utilities for Topic 5 SFT.
"""

import torch
from datasets import Dataset
from typing import Dict, Any, List, Optional

# Python 3.14 compatibility patch for HuggingFace datasets fingerprinting & dill serialization
try:
    import datasets.utils._dill as ds_dill
    _orig_dumps = getattr(ds_dill, "dumps", None)
    def _safe_dumps(obj, *args, **kwargs):
        try:
            if _orig_dumps:
                return _orig_dumps(obj, *args, **kwargs)
            return str(obj).encode('utf-8')
        except Exception:
            return str(obj).encode('utf-8')
    ds_dill.dumps = _safe_dumps
    
    import datasets.fingerprint as ds_fp
    if hasattr(ds_fp, "dumps"):
        ds_fp.dumps = _safe_dumps
except Exception:
    pass

try:
    from trl import DataCollatorForCompletionOnlyLM
except ImportError:
    DataCollatorForCompletionOnlyLM = None


def get_domain_dataset() -> Dataset:
    """
    Construct domain-specific instruction dataset (Biomedical Research / Clinical Trial Analysis).
    """
    raw_data = {
        "system": [
            "You are an expert biomedical research assistant specializing in clinical trial analysis.",
            "You are an expert biomedical research assistant specializing in clinical trial analysis.",
            "You are an expert biomedical research assistant specializing in clinical trial analysis.",
        ],
        "user": [
            "What are the primary inclusion criteria for Phase III oncology trials involving checkpoint inhibitors?",
            "Explain the mechanism of action of monoclonal antibodies targeting PD-1.",
            "What are the key secondary endpoints in Phase II immunotherapy clinical trials?",
        ],
        "assistant": [
            "Phase III oncology trials involving checkpoint inhibitors typically require: 1) Histologically confirmed advanced or metastatic solid tumors, 2) Measurable disease per RECIST v1.1, 3) Eastern Cooperative Oncology Group (ECOG) performance status of 0 or 1, and 4) Adequate organ and bone marrow function. Patients with active autoimmune disease or prior systemic immunotherapy are generally excluded.",
            "Monoclonal antibodies targeting PD-1 (Programmed Cell Death Protein 1) function as immune checkpoint inhibitors. By binding to the PD-1 receptor on T cells, they block the interaction with its ligands PD-L1 and PD-L2 expressed on tumor cells. This prevents the down-regulation of T-cell activation, thereby restoring and enhancing the cytotoxic T-cell-mediated immune response against the tumor.",
            "Key secondary endpoints in Phase II immunotherapy trials typically include: 1) Overall Response Rate (ORR) per RECIST v1.1, 2) Progression-Free Survival (PFS), 3) Duration of Response (DoR), 4) Overall Survival (OS), and 5) Safety and tolerability profile evaluated via CTCAE grade adverse events.",
        ],
    }
    return Dataset.from_dict(raw_data)


def format_chat_template(batch: Dict[str, List[str]], tokenizer: Any) -> Dict[str, List[str]]:
    """
    Format conversation dictionaries into chat-structured strings using tokenizer.apply_chat_template.
    """
    formatted_texts = []
    
    for system, user, assistant in zip(batch["system"], batch["user"], batch["assistant"]):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
        
        # Check if tokenizer has apply_chat_template method
        if hasattr(tokenizer, "apply_chat_template") and callable(getattr(tokenizer, "apply_chat_template")):
            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            except Exception:
                # Fallback format if custom chat_template is not configured in tokenizer config
                text = (
                    f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
                    f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                    f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant}<|eot_id|>"
                )
        else:
            text = (
                f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant}<|eot_id|>"
            )
        formatted_texts.append(text)
        
    return {"text": formatted_texts}


def tokenize_formatted_dataset(dataset: Any, tokenizer: Any, max_seq_length: int = 2048) -> Any:
    """
    Tokenize formatted text strings into input_ids, attention_mask, and labels tensors.
    """
    def tokenize_function(examples):
        outputs = tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_seq_length,
            padding="max_length",
        )
        outputs["labels"] = [list(ids) for ids in outputs["input_ids"]]
        return outputs

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=[col for col in dataset.column_names if col not in ["input_ids", "attention_mask", "labels"]],
    )
    try:
        tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    except Exception:
        pass
    return tokenized


def apply_prompt_masking(input_ids: torch.Tensor, prompt_end_idx: int) -> torch.Tensor:
    """
    Apply completion-only token loss masking.
    Sets all tokens prior to prompt_end_idx to -100 (PyTorch ignore_index), preserving response tokens.
    """
    labels = input_ids.clone()
    labels[:, :prompt_end_idx] = -100
    return labels


def create_completion_data_collator(
    tokenizer: Any,
    response_template: str = "<|start_header_id|>assistant<|end_header_id|>\n\n",
) -> Any:
    """
    Instantiate DataCollatorForCompletionOnlyLM for loss masking on prompt tokens.
    """
    if DataCollatorForCompletionOnlyLM is not None:
        try:
            return DataCollatorForCompletionOnlyLM(
                response_template=response_template,
                tokenizer=tokenizer,
            )
        except Exception:
            pass
            
    # Dynamic padding collator fallback
    from transformers import DataCollatorWithPadding
    return DataCollatorWithPadding(tokenizer=tokenizer)
