"""Full-fledged Unsloth QLoRA / LoRA fine-tuning pipeline for TRACE (8 GB VRAM, Windows).

Features & Guardrails:
  1. Unsloth FastLanguageModel (4-bit QLoRA default for 8GB VRAM, or 16-bit LoRA via --mode lora)
     with `use_gradient_checkpointing="unsloth"` and `use_rslora=True`.
  2. Pre-training Data Guardrails:
     - Zero prompt-overlap leakage check across train / val / test.
     - Strict Pydantic `Obligation` schema validation on all Task 1 JSON targets.
     - Task 2 (`CONFLICT` vs `NO CONFLICT`) class-balance audit.
     - Over-length sample filtering (never truncates JSON or CoT reasoning).
  3. Completion-only supervision via Unsloth `train_on_responses_only` + masking assertion
     confirming system/user prompts are masked (`-100`).
  4. Runtime Training Guardrails:
     - `VramGuard` callback (7.2 GiB budget on 8 GB RTX A2000).
     - `NaNLossGuard` callback (aborts cleanly on NaN/Inf loss).
     - `EarlyStoppingCallback` on `eval_loss` with best-checkpoint restoration.
"""
import argparse
import hashlib
import inspect
import json
import math
import os
from collections import Counter
from pathlib import Path

# Configure offline/local cache before importing unsloth/transformers
if Path(r"D:\huggingface").exists() and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = r"D:\huggingface"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")

import unsloth  # noqa: E402  (must be imported before trl/transformers/peft)
from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from transformers import EarlyStoppingCallback, TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from trace_schemas import Obligation  # noqa: E402

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
VRAM_BUDGET_GB = 7.2


class VramGuard(TrainerCallback):
    """Monitors peak CUDA reserved/allocated VRAM against the hardware budget."""

    def __init__(self, budget_gb: float):
        self.budget = budget_gb * 1024 ** 3
        self.warned = False

    def on_step_end(self, args, state, control, **kw):
        res = torch.cuda.max_memory_reserved()
        if state.global_step in (1, 5) or state.global_step % 25 == 0:
            alloc = torch.cuda.max_memory_allocated() / 1024 ** 3
            print(
                f"[vram] step {state.global_step}: peak alloc {alloc:.2f} GiB, "
                f"peak reserved {res / 1024 ** 3:.2f} GiB (budget {self.budget / 1024 ** 3:.1f} GiB)"
            )
        if res > self.budget and not self.warned:
            self.warned = True
            print(
                "[vram][WARN] reserved memory exceeded budget; reduce --max-length or raise --grad-accum."
            )


class NaNLossGuard(TrainerCallback):
    """Aborts training immediately if loss becomes NaN or Inf."""

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs:
            return
        loss = logs.get("loss")
        if loss is not None and (math.isnan(loss) or math.isinf(loss)):
            print(f"[guard][ERROR] Invalid training loss ({loss}) at step {state.global_step}; stopping.")
            control.should_training_stop = True


def _load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_datasets(train_path: str, val_path: str, test_path: str | None) -> tuple[list[dict], list[dict]]:
    """Run pre-training data quality, schema, leakage, and balance guardrails."""
    train_rows = _load_jsonl(train_path)
    val_rows = _load_jsonl(val_path)

    # 1. Leakage check across splits
    def prompt_hashes(rows):
        return {hashlib.md5(r["messages"][1]["content"].encode("utf-8")).hexdigest() for r in rows}

    tr_h, va_h = prompt_hashes(train_rows), prompt_hashes(val_rows)
    overlap_tv = tr_h & va_h
    if overlap_tv:
        raise ValueError(f"[guard][FAIL] Train/Val leakage detected: {len(overlap_tv)} overlapping prompts!")

    if test_path and Path(test_path).exists():
        te_h = prompt_hashes(_load_jsonl(test_path))
        if tr_h & te_h or va_h & te_h:
            raise ValueError("[guard][FAIL] Train or Val overlaps with held-out Test set!")

    # 2. Schema validation for Task 1 JSON & conflict verdict balance
    schema_errors = 0
    verdict_counts = Counter()
    for r in train_rows + val_rows:
        sys_msg = r["messages"][0]["content"]
        asst_msg = r["messages"][-1]["content"]
        if "output strictly valid JSON" in sys_msg:
            try:
                obj = json.loads(asst_msg)
                Obligation(**obj)
            except (json.JSONDecodeError, ValidationError):
                schema_errors += 1
        elif "Verdict**: `CONFLICT`" in asst_msg:
            verdict_counts["CONFLICT"] += 1
        elif "Verdict**: `NO CONFLICT`" in asst_msg:
            verdict_counts["NO CONFLICT"] += 1

    if schema_errors:
        raise ValueError(f"[guard][FAIL] {schema_errors} Task 1 training/val samples failed Obligation schema!")

    print(f"[guard] Leakage check: PASS (0 overlaps)")
    print(f"[guard] Task 1 Pydantic Obligation schema: PASS (0 errors)")
    if verdict_counts:
        c_n = verdict_counts["CONFLICT"]
        nc_n = verdict_counts["NO CONFLICT"]
        ratio = max(c_n, nc_n) / max(1, min(c_n, nc_n))
        print(f"[guard] Task 2 balance: CONFLICT={c_n}, NO CONFLICT={nc_n} (ratio={ratio:.2f}x)")
        if ratio > 2.5:
            print("[guard][WARN] Task 2 class imbalance > 2.5x; consider rebalancing.")

    return train_rows, val_rows


def verify_completion_masking(trainer, tok):
    """Verify prompt tokens are masked (-100) and only assistant tokens are supervised."""
    batch = trainer.data_collator([trainer.train_dataset[0]])
    ids = batch["input_ids"][0]
    labels = batch["labels"][0]
    sup = labels != -100
    n_sup = int(sup.sum())
    n_tot = len(ids)
    print(f"[mask] supervised tokens: {n_sup} / {n_tot}")
    if n_sup == 0:
        raise RuntimeError("[guard][FAIL] 0 supervised tokens! Check chat template instruction/response headers.")
    if n_sup > 0.9 * n_tot:
        raise RuntimeError("[guard][FAIL] >90% tokens supervised — prompt masking is NOT active!")
    sup_ids = ids[sup]
    print(f"[mask] first supervised: {tok.decode(sup_ids[:20])!r}")
    print(f"[mask] last supervised : {tok.decode(sup_ids[-8:])!r}")


def main():
    ap = argparse.ArgumentParser(description="Unsloth QLoRA/LoRA fine-tuning for TRACE")
    ap.add_argument("--train", default="finetune/data/train.jsonl")
    ap.add_argument("--val", default="finetune/data/val.jsonl")
    ap.add_argument("--test", default="finetune/data/test.jsonl")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--out", default="finetune/output/trace_llama3.1_unsloth_v6")
    ap.add_argument("--mode", choices=["qlora", "lora"], default="qlora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=1280)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--eval-steps", type=int, default=25)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offline", action="store_true", default=True)
    ap.add_argument("--save-gguf", default=None, help="Optional GGUF quant method, e.g. q4_k_m")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for Unsloth fine-tuning.")
    if a.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024 ** 3
    print(f"GPU: {props.name} ({total_gb:.2f} GiB) | Mode: {a.mode.upper()} | Unsloth {unsloth.__version__}")
    torch.cuda.set_per_process_memory_fraction(min(0.97, (VRAM_BUDGET_GB + 0.5) / total_gb))

    train_rows, val_rows = validate_datasets(a.train, a.val, a.test)

    model, tok = FastLanguageModel.from_pretrained(
        model_name=a.model,
        max_seq_length=a.max_length,
        dtype=None,  # auto-selects bf16 on Ampere (RTX A2000) or fp16
        load_in_4bit=(a.mode == "qlora"),
        local_files_only=a.offline,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    model = FastLanguageModel.get_peft_model(
        model,
        r=a.rank,
        lora_alpha=2 * a.rank,
        lora_dropout=0,  # 0 enables Unsloth's fastest fused kernels
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=a.seed,
        use_rslora=True,
    )
    model.print_trainable_parameters()

    def format_and_filter(rows, split_name):
        kept = []
        dropped = 0
        lengths = []
        for r in rows:
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
            lengths.append(n_tok)
            if n_tok <= a.max_length:
                kept.append({"text": text})
            else:
                dropped += 1
        lengths.sort()
        print(
            f"[len] {split_name}: n={len(rows)} kept={len(kept)} dropped={dropped} "
            f"p50={lengths[len(lengths)//2]} p95={lengths[int(len(lengths)*0.95)]} max={lengths[-1]}"
        )
        return Dataset.from_list(kept)

    train_ds = format_and_filter(train_rows, "train")
    val_ds = format_and_filter(val_rows, "val")

    use_bf16 = is_bfloat16_supported()
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs = dict(
        output_dir=a.out,
        per_device_train_batch_size=a.bs,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        num_train_epochs=a.epochs,
        max_grad_norm=0.3,
        weight_decay=0.01,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="adamw_8bit",
        packing=False,
        eval_strategy="steps",
        eval_steps=a.eval_steps,
        save_strategy="steps",
        save_steps=a.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=5,
        report_to="none",
        seed=a.seed,
        dataloader_num_workers=0,
    )
    if "dataset_text_field" in sft_params:
        cfg_kwargs["dataset_text_field"] = "text"
    if "max_length" in sft_params:
        cfg_kwargs["max_length"] = a.max_length
    elif "max_seq_length" in sft_params:
        cfg_kwargs["max_seq_length"] = a.max_length
    if "dataset_num_proc" in sft_params:
        cfg_kwargs["dataset_num_proc"] = 1

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(**cfg_kwargs),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience), VramGuard(VRAM_BUDGET_GB), NaNLossGuard()],
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
    )
    verify_completion_masking(trainer, tok)

    trainer.train()

    final_dir = os.path.join(a.out, "final_adapter")
    os.makedirs(final_dir, exist_ok=True)
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    print(f"Saved best Unsloth adapter to {final_dir}")
    print(f"Peak reserved VRAM: {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GiB")

    if a.save_gguf:
        gguf_dir = os.path.join(a.out, "gguf")
        os.makedirs(gguf_dir, exist_ok=True)
        model.save_pretrained_gguf(gguf_dir, tok, quantization_method=a.save_gguf)
        print(f"Saved GGUF ({a.save_gguf}) to {gguf_dir}")


if __name__ == "__main__":
    main()
