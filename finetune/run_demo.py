"""Live Demonstration of TRACE Fine-Tuned v3 Model
Runs the 3 core compliance reasoning tasks:
1. Contract Conflict & Gap Detection (Task 2)
2. Regulatory Obligation Extraction to JSON (Task 1)
3. Evidence-Grounded Legal Copilot with Precise Citations (Task 3)
"""
import json
import sys
import torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
ADAPTER_DIR = "finetune/output/trace_llama3.1_lora_v3/final_adapter"

def load_v3():
    print("=" * 70)
    print(" Loading TRACE v3 Fine-Tuned Model into GPU...")
    print("=" * 70)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map={"": 0}, dtype=dtype)
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()
    print(" TRACE v3 Model Ready!\n")
    return model, tok

def generate(model, tok, messages, max_new=650):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
            eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")]
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def run_demo():
    model, tok = load_v3()
    rows = [json.loads(line) for line in open("finetune/data/test.jsonl", encoding="utf-8")]
    
    # Select 1 sample for each task
    samples = {}
    for r in rows:
        t = r["meta"]["task"]
        if t not in samples:
            samples[t] = r
        if len(samples) == 3:
            break

    task_titles = {
        "conflict": "TASK 2: CONTRACT CONFLICT & GAP DETECTION",
        "extraction": "TASK 1: OBLIGATION EXTRACTION (STRICT JSON)",
        "copilot": "TASK 3: EVIDENCE-GROUNDED LEGAL COPILOT"
    }

    for task_name in ["conflict", "extraction", "copilot"]:
        sample = samples[task_name]
        print("\n" + "=" * 70)
        print(f" {task_titles[task_name]}")
        print("=" * 70)
        print("\n[USER INPUT PROMPT]:\n")
        print(sample["messages"][1]["content"][:400] + ("..." if len(sample["messages"][1]["content"]) > 400 else ""))
        print("\n" + "-" * 70)
        print("[TRACE v3 MODEL OUTPUT]:\n")
        max_new = 350 if task_name == "extraction" else 650
        output = generate(model, tok, sample["messages"][:2], max_new=max_new)
        print(output)
        print("-" * 70)

if __name__ == "__main__":
    run_demo()
