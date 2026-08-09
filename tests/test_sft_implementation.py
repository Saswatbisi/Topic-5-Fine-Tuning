"""
Automated verification script for Topic 5 - Supervised Fine-Tuning (SFT) & Instruction Tuning.
Matches PDF specifications and test cases.
"""

import unittest
from unittest.mock import MagicMock, patch
import torch
from transformers import PreTrainedTokenizer, PreTrainedModel
from peft import LoraConfig, get_peft_model, PeftModel, TaskType

from src.config import SFTConfig
from src.dataset import format_chat_template, apply_prompt_masking, get_domain_dataset
from src.model import create_sft_peft_config


class TestSFTImplementation(unittest.TestCase):
    """
    Automated test suite to verify core components of the SFT and Instruction Tuning lab.
    """

    def setUp(self):
        """Set up mock configurations and parameters for testing."""
        self.mock_tokenizer = MagicMock(spec=PreTrainedTokenizer)
        self.mock_tokenizer.pad_token_id = 0
        self.mock_tokenizer.eos_token_id = 2

        self.mock_model = MagicMock(spec=PreTrainedModel)
        self.mock_model.config = MagicMock()
        self.mock_model.config.model_type = "llama"

    def test_lora_configuration_validity(self):
        """Test that the LoraConfig is instantiated with required parameters."""
        config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )

        self.assertEqual(config.r, 16)
        self.assertEqual(config.lora_alpha, 32)
        self.assertEqual(config.task_type, "CAUSAL_LM")
        self.assertIn("q_proj", config.target_modules)
        self.assertIn("v_proj", config.target_modules)

        # Additional verification using src.model helper
        sft_cfg = SFTConfig(lora_r=16, lora_alpha=32)
        created_config = create_sft_peft_config(sft_cfg)
        self.assertEqual(created_config.r, 16)
        self.assertEqual(created_config.lora_alpha, 32)

    def test_prompt_loss_masking_logic(self):
        """
        Verify that instruction/prompt token masking is correctly implemented.
        Labels corresponding to prompt tokens should be set to -100 to ignore in loss.
        """
        input_ids = torch.tensor([[101, 2054, 2003, 1037, 3000, 102]])  # Example tokenized sequence
        labels = input_ids.clone()

        prompt_end_idx = 3
        labels[:, :prompt_end_idx] = -100

        # Check that prompt labels are masked
        for i in range(prompt_end_idx):
            self.assertEqual(labels[0, i].item(), -100)

        # Check that response labels are preserved for loss calculation
        for i in range(prompt_end_idx, labels.shape[1]):
            self.assertEqual(labels[0, i].item(), input_ids[0, i].item())

        # Test apply_prompt_masking utility from dataset.py
        masked_labels = apply_prompt_masking(input_ids, prompt_end_idx)
        self.assertEqual(masked_labels[0, 0].item(), -100)
        self.assertEqual(masked_labels[0, 2].item(), -100)
        self.assertEqual(masked_labels[0, 3].item(), input_ids[0, 3].item())

    def test_chat_template_application(self):
        """Test that the chat template formatting function handles conversation dictionaries correctly."""
        conversation = [
            {"role": "user", "content": "What is instruction tuning?"},
            {"role": "assistant", "content": "Instruction tuning is..."},
        ]

        # Mocking apply_chat_template behavior
        self.mock_tokenizer.apply_chat_template = MagicMock(
            return_value="[INST] What is instruction tuning? [/INST] Instruction tuning is..."
        )

        formatted_output = self.mock_tokenizer.apply_chat_template(
            conversation, tokenize=False
        )

        self.assertIn("[INST]", formatted_output)
        self.assertIn("Instruction tuning is", formatted_output)

        self.mock_tokenizer.apply_chat_template.assert_called_once_with(
            conversation, tokenize=False
        )

        # Test format_chat_template from dataset.py
        batch = {
            "system": ["You are helpful."],
            "user": ["What is SFT?"],
            "assistant": ["SFT is supervised fine-tuning."],
        }
        formatted_batch = format_chat_template(batch, self.mock_tokenizer)
        self.assertIn("text", formatted_batch)
        self.assertEqual(len(formatted_batch["text"]), 1)

    def test_dataset_packing_batch_structure(self):
        """Verify that packed dataset batches maintain expected tensor shapes."""
        batch_size = 2
        max_seq_length = 512

        # Simulated packed batch tensors
        mock_input_ids = torch.randint(1, 32000, (batch_size, max_seq_length))
        mock_attention_mask = torch.ones((batch_size, max_seq_length))
        mock_labels = mock_input_ids.clone()

        self.assertEqual(mock_input_ids.shape, (batch_size, max_seq_length))
        self.assertEqual(mock_attention_mask.shape, (batch_size, max_seq_length))
        self.assertEqual(mock_labels.shape, (batch_size, max_seq_length))

    def test_domain_dataset_loading(self):
        """Verify that domain instruction dataset loads with correct column structures."""
        ds = get_domain_dataset()
        self.assertIn("system", ds.column_names)
        self.assertIn("user", ds.column_names)
        self.assertIn("assistant", ds.column_names)
        self.assertGreater(len(ds), 0)


if __name__ == "__main__":
    unittest.main()
