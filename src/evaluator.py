"""
Qualitative evaluation and verification payload execution for Topic 5 fine-tuned adapter model.
"""

import torch
from typing import Any, Optional


def run_sft_verification_payload(
    model: Any,
    tokenizer: Any,
    test_system: Optional[str] = None,
    test_user: Optional[str] = None,
    max_new_tokens: int = 256,
) -> str:
    """
    Format test verification prompt using chat template and execute inference pass.
    """
    if test_system is None:
        test_system = "You are an expert biomedical research assistant specializing in clinical trial analysis."
    if test_user is None:
        test_user = "What are the key patient requirements for enrolling in clinical trials using targeted molecular therapies?"

    messages = [
        {"role": "system", "content": test_system},
        {"role": "user", "content": test_user},
    ]

    # Format prompt using chat template
    if hasattr(tokenizer, "apply_chat_template") and callable(getattr(tokenizer, "apply_chat_template")):
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            prompt = (
                f"<|start_header_id|>system<|end_header_id|>\n\n{test_system}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{test_user}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            )
    else:
        prompt = (
            f"<|start_header_id|>system<|end_header_id|>\n\n{test_system}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{test_user}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

    print("\n--- Running Verification Generation ---")
    print(f"Formatted Input Prompt:\n{prompt}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id

    # Handle model device placement if model is on device
    if hasattr(model, "to") and not hasattr(model, "hf_device_map"):
        try:
            model = model.to(device)
        except Exception:
            pass

    model.eval()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            do_sample=True,
            top_p=0.9,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

    decoded_output = tokenizer.decode(outputs[0], skip_special_tokens=False)
    print("\nGenerated Response Output:")
    try:
        print(decoded_output)
    except UnicodeEncodeError:
        print(decoded_output.encode("ascii", errors="backslashreplace").decode("ascii"))
    print("\n--- Verification Completed Successfully ---")
    return decoded_output
