# TRACE: Llama 3.1 QLoRA Fine-Tuning Pipeline

This pipeline fine-tunes **Llama 3.1 8B Instruct** for the TRACE (Traceable Reasoning & Compliance Engine) platform using Parameter-Efficient Fine-Tuning (PEFT / QLoRA), tailored specifically for an **8GB VRAM GPU** (NVIDIA RTX A2000 / RTX 3070/4060 Laptop or Desktop).

---

## Architecture & Objectives (Option D: Multi-Task Mixture)

The fine-tuning trains the model across three real-world legal and compliance tasks:

1. **Structured Obligation & Entity Extraction**:
   - Parses raw contract clauses (MSAs, SOWs, DPAs, SLAs, security playbooks) and statutory directives into structured JSON with Actor, Action, Object, Recipient, Trigger, and Deadline attributes.
2. **Cross-Document Conflict & Gap Reasoning**:
   - Compares multi-party contractual obligations against statutory rules (e.g. 72-hour vendor breach notification SLA vs. mandatory 6-hour CERT-In reporting window under Section 70B(6) IT Act).
   - Generates mathematical timeline incompatibility analysis, conflict confidence scores, and recommended contract amendments.
3. **Strict Evidence-Grounded Copilot Q&A**:
   - Answers compliance inquiries strictly grounded in retrieved evidence chunks, citing exact document references (`[DOC-ID] Section X.Y`), preventing hallucinations.

---

## Directory Structure

```text
finetune/
├── data/
│   ├── train.jsonl             # Multi-task training set (ChatML format)
│   └── val.jsonl               # Validation set
├── output/
│   └── trace_llama3.1_lora/    # Training checkpoints and final adapter
│       └── final_adapter/
├── data_generator.py           # Domain dataset synthesis from TRACE schemas
├── train_qlora.py              # 4-bit NF4 QLoRA trainer with gradient checkpointing
├── evaluate_model.py           # Multi-task evaluation script
├── export_to_ollama.py         # Ollama Modelfile and registration
└── Modelfile                   # Configured Ollama model manifest
```

---

## Hardware & Training Configuration

| Parameter | Value | Justification |
| :--- | :--- | :--- |
| **Quantization** | 4-bit NF4 (`bitsandbytes`) | Reduces base model weights from 16 GB to ~5.5 GB VRAM |
| **LoRA Rank ($r$)** | 16 | Sufficient capacity for domain instruction learning |
| **LoRA Alpha ($\alpha$)** | 32 | $2 \times r$ scaling factor for stable gradient updates |
| **Target Modules** | All linear projections (`q, k, v, o, gate, up, down`) | Maximizes representation adaptation |
| **Batch Size** | 1 per device | Fits within 8GB VRAM envelope |
| **Gradient Accumulation** | 4 steps | Effective batch size of 4 |
| **Optimizer** | `paged_adamw_8bit` | Offloads optimizer states dynamically to prevent OOM |
| **Checkpointing** | Activation checkpointing enabled | Discards intermediate activations during forward pass |

---

## Step-by-Step Execution Guide

### 1. Generate Domain Dataset
```bash
python finetune/data_generator.py
```

### 2. Run QLoRA Fine-Tuning
```bash
python finetune/train_qlora.py
```

### 3. Evaluate the Fine-Tuned Model
```bash
python finetune/evaluate_model.py
```

### 4. Deploy into Ollama for TRACE Copilot
```bash
python finetune/export_to_ollama.py
```

### 5. Activate in TRACE Backend
Update `backend/.env`:
```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=trace-llama3.1
OLLAMA_BASE_URL=http://127.0.0.1:11434
```
Restart TRACE backend:
```powershell
.\run.bat
```
