"""Continuation fine-tune: loads existing LoRA adapter and trains for N more steps
on the regenerated dataset (chain-of-thought ordering fix for Task 2 conflict verdicts).

Usage:
    python finetune/continue_qlora.py
"""
import argparse
import os

import torch
from datasets import load_dataset
from peft import PeftModel, LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
VRAM_BUDGET_GB = 7.2


def token_len(tok, messages):
    text = tok.apply_chat_template(messages, tokenize=False)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def to_prompt_completion(ex):
    m = ex["messages"]
    return {"prompt": m[:-1], "completion": [m[-1]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="finetune/data/train.jsonl")
    ap.add_argument("--val",   default="finetune/data/val.jsonl")
    ap.add_argument("--adapter", default="finetune/output/trace_llama3.1_lora/final_adapter")
    ap.add_argument("--out",   default="finetune/output/trace_llama3.1_lora_v2")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lr",    type=float, default=5e-5)   # lower LR for continuation
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--bs",    type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--rank",  type=int, default=16)
    ap.add_argument("--seed",  type=int, default=42)
    ap.add_argument("--oversample-nc", type=int, default=3, help="Oversampling multiplier for NO CONFLICT samples")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required.")
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024 ** 3
    print(f"GPU: {props.name} ({total_gb:.2f} GiB)")
    torch.cuda.set_per_process_memory_fraction(min(0.97, (VRAM_BUDGET_GB + 0.5) / total_gb))
    torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Compute dtype: {'bf16' if use_bf16 else 'fp16'}")

    tok = AutoTokenizer.from_pretrained(a.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    ds = load_dataset("json", data_files={"train": a.train, "validation": a.val})
    ds = ds.map(lambda ex: {"n": token_len(tok, ex["messages"])})
    ds = ds.filter(lambda ex: ex["n"] <= a.max_length)
    # Over-sample NO CONFLICT rows to calibrate decision boundary and eliminate false alarms
    from datasets import concatenate_datasets
    if a.oversample_nc > 0:
        nc_train = ds["train"].filter(lambda ex: "Verdict**: `NO CONFLICT`" in ex["messages"][-1]["content"])
        ds["train"] = concatenate_datasets([ds["train"]] + [nc_train] * a.oversample_nc).shuffle(seed=a.seed)
        print(f"[data] train={len(ds['train'])} (incl. {a.oversample_nc}x NO CONFLICT oversampling), val={len(ds['validation'])}")
    else:
        conflict_train = ds["train"].filter(lambda ex: "CONFLICT" in ex["messages"][-1]["content"])
        ds["train"] = concatenate_datasets([ds["train"], conflict_train]).shuffle(seed=a.seed)
        print(f"[data] train={len(ds['train'])}, val={len(ds['validation'])}")
    ds = ds.map(to_prompt_completion, remove_columns=ds["train"].column_names)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb,
                                                 device_map={"": 0}, dtype=dtype,
                                                 attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Load existing adapter weights - no new LoRA, continue on same modules
    model = PeftModel.from_pretrained(model, a.adapter, is_trainable=True)
    model.print_trainable_parameters()

    cfg = SFTConfig(
        output_dir=a.out,
        per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        max_steps=a.steps,           # fixed steps, not epochs
        max_grad_norm=0.3,
        weight_decay=0.0,
        bf16=use_bf16, fp16=not use_bf16,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=a.max_length, packing=False, completion_only_loss=True,
        eval_strategy="steps", eval_steps=max(10, a.steps // 2), save_strategy="steps", save_steps=max(10, a.steps // 2),
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=5, report_to="none", seed=a.seed,
        dataloader_num_workers=0, dataset_num_proc=None,
    )
    trainer = SFTTrainer(model=model, args=cfg,
                         train_dataset=ds["train"], eval_dataset=ds["validation"],
                         processing_class=tok)
    trainer.train()

    final = os.path.join(a.out, "final_adapter")
    os.makedirs(final, exist_ok=True)
    trainer.model.save_pretrained(final)
    tok.save_pretrained(final)
    print(f"Saved updated adapter to {final}")
    print(f"Peak reserved VRAM: {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GiB")


if __name__ == "__main__":
    main()
