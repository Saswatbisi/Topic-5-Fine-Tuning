# Topic 5: Supervised Fine-Tuning (SFT) & Instruction Tuning

A production-grade implementation of **Supervised Fine-Tuning (SFT)** and **Instruction Tuning** using Hugging Face `transformers`, `peft`, `bitsandbytes`, and `trl` (`SFTTrainer`, `DataCollatorForCompletionOnlyLM`).

---

## 1. 120-Minute Structured Class Timeline

| Time Segment | Module / Activity | Core Focus & Deliverables |
| :--- | :--- | :--- |
| **00:00 - 00:25** (25 min) | Lecture: SFT Foundations & Instruction Curation | Understanding instruction tuning vs. base model pre-training. Chat templates, system prompts, role delimitation (system, user, assistant), and data curation hygiene. |
| **00:25 - 00:50** (25 min) | Lecture: Advanced SFT Mechanics & Token Masking | Token masking strategies (`DataCollatorForCompletionOnlyLM`), packing vs. padding, sequence length limits, and optimization hyperparameters (learning rate schedules, warmup ratios, cosine decay). |
| **00:50 - 01:25** (35 min) | Live Coding & Architecture Breakdown | Setting up Hugging Face transformers, datasets, and trl (`SFTTrainer`). Implementing custom chat templates and verifying token mask application visually. |
| **01:25 - 02:00** (35 min) | Hands-On Lab: Domain-Specific Fine-Tuning | End-to-end execution of an SFT training script on a custom domain-specific dataset utilizing parameter-efficient methods (LoRA/QLoRA) and DeepSpeed integration. |
| **02:00 - 02:10** (10 min) | Review, Evaluation, & Q&A | Running verification test payloads, inspecting loss curves via TensorBoard/WandB, and troubleshooting common divergence or OOM (Out Of Memory) issues. |

---

## 2. Core Concepts & Mathematical Foundations

### Instruction Tuning vs. Base Model Pre-Training
Pre-training optimizes a language model to predict the next token over raw internet text distributions:
$$\mathcal{L}_{\text{pretrain}}(\theta) = -\sum_{t=1}^{T} \log P(x_t \mid x_{<t}; \theta)$$

Supervised Fine-Tuning (SFT) restricts gradient calculations exclusively to high-quality, task-specific prompt-response pairs, conditioning the model to respond as an interactive assistant.

### The Chat Template Standard
Modern instruction-tuned architectures depend on strict delimiters to separate system directives, user queries, and assistant responses.

| Role | Purpose | Token Representation Example (Llama-3 / ChatML) |
| :--- | :--- | :--- |
| **System** | Sets persona, constraints, and operational bounds | `<|start_header_id|>system<|end_header_id|>\n\n` |
| **User** | Provides the prompt, query, or instruction | `<|start_header_id|>user<|end_header_id|>\n\n` |
| **Assistant** | Generates the target output response | `<|start_header_id|>assistant<|end_header_id|>\n\n` |

### Token Loss Masking Mechanics (`DataCollatorForCompletionOnlyLM`)
Standard next-token cross-entropy loss evaluates every token in a sequence—including prompt context. Instruction tuning applies **Completion-Only Token Masking**:
1. Full sequence is tokenized.
2. Loss label array initialized with `-100` (PyTorch `ignore_index`).
3. Tokens prior to response delimiter (`<|start_header_id|>assistant<|end_header_id|>\n\n`) remain masked (`-100`).
4. Assistant completion tokens retain raw token IDs.

$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=m}^{T} \log P(x_t \mid x_{<t}; \theta)$$
Where $m$ is the start index of the assistant response.

---

## 3. Code Base Structure

```
Topic-5/
├── src/
│   ├── __init__.py
│   ├── config.py         # SFT & QLoRA hyperparameter configuration dataclass
│   ├── dataset.py        # Instruction dataset formatting & DataCollatorForCompletionOnlyLM
│   ├── evaluator.py      # Verification payload generation and model adapter testing
│   ├── model.py          # 4-bit QLoRA loading, LoRA configuration, and adapter saving
│   ├── trainer.py        # SFTTrainer training loop setup
│   └── utils.py          # Token masking visualizer and memory metrics
├── tests/
│   ├── __init__.py
│   └── test_sft_implementation.py  # Automated unittest verification suite
├── main.py               # Complete end-to-end SFT fine-tuning execution script
├── requirements.txt      # Dependency requirements
└── README.md             # Theoretical & practical guide
```

---

## 4. Execution Instructions

### Running the Automated Test Verification Suite
Run the full `unittest` suite matching PDF specs:

```bash
python -m unittest tests/test_sft_implementation.py
```

### Running the End-to-End SFT Pipeline
Execute the full SFT fine-tuning and qualitative validation pipeline:

```bash
python main.py
```

---

## 5. Practical Lab Grading Rubric (100 Points Total)

* **Category 1: Dataset Preparation & Chat Templating (20 Points)** - `apply_chat_template` formatting and prompt token masking (`-100`).
* **Category 2: Model Loading & PEFT/LoRA Configuration (20 Points)** - 4-bit quantization, `LoraConfig` instantiation with target modules (`q_proj`, `v_proj`, etc.).
* **Category 3: SFT Training Setup & Execution (25 Points)** - `SFTTrainer` setup, learning rate schedules, gradient accumulation steps, and convergence execution.
* **Category 4: Evaluation & Qualitative Validation (20 Points)** - Fine-tuned adapter model reloading and verification payload generation.
* **Category 5: Code Quality, Efficiency & Best Practices (15 Points)** - Modular PEP 8 code structure, clean error handling, GPU/CPU hardware fallbacks.
