"""Merge the LoRA adapter into FULL-PRECISION Llama 3.1 8B (bf16) for GGUF export.
Do NOT merge into the bnb-4bit checkpoint: that bakes quantisation error into the merged weights.
Needs ~17 GB free system RAM (runs on CPU, so VRAM is irrelevant).

    python finetune/merge_lora.py
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="unsloth/Meta-Llama-3.1-8B-Instruct")  # ungated, unquantised sibling of the training base
ap.add_argument("--adapter", default="finetune/output/trace_llama3.1_lora/final_adapter")
ap.add_argument("--out", default="finetune/output/trace_merged")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.adapter)
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
model.save_pretrained(a.out, safe_serialization=True)
tok.save_pretrained(a.out)
print(f"Merged model saved to {a.out}")
