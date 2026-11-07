"""QLoRA fine-tuning of Llama 3.1 8B Instruct for TRACE (8 GB VRAM, Windows, TRL 1.x).

Key points vs v1
  * Completion-only loss. `DataCollatorForCompletionOnlyLM` was REMOVED from recent TRL, so we use the
    supported route: convert each sample to prompt/completion format and set completion_only_loss=True.
    Loss is computed only on the assistant reply (+ <|eot_id|>), never on system/user tokens. A sanity
    check prints exactly which tokens are supervised.
  * bf16 compute (Ampere RTX A2000 supports it natively; no GradScaler, no fp16 overflow). Falls back to fp16.
  * SDPA attention.
  * We build the PEFT model ourselves and skip `prepare_model_for_kbit_training`: that helper upcasts the
    fp16 embedding + lm_head (~0.5B params each for Llama 3.1) to fp32, costing roughly 2 GB of VRAM.
  * Over-length samples are dropped (truncation would cut the completion and teach unterminated JSON).
  * Early stopping on eval loss, best checkpoint restored, VRAM guard that prints peak reserved memory.
"""
import argparse
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback,
                          TrainerCallback)
from trl import SFTConfig, SFTTrainer

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
VRAM_BUDGET_GB = 7.2


class VramGuard(TrainerCallback):
    def __init__(self, budget_gb):
        self.budget = budget_gb * 1024 ** 3
        self.warned = False

    def on_step_end(self, args, state, control, **kw):
        res = torch.cuda.max_memory_reserved()
        if state.global_step in (1, 5) or state.global_step % 25 == 0:
            alloc = torch.cuda.max_memory_allocated() / 1024 ** 3
            print(f"[vram] step {state.global_step}: peak allocated {alloc:.2f} GiB, peak reserved {res / 1024 ** 3:.2f} GiB (budget {self.budget / 1024 ** 3:.1f})")
        if res > self.budget and not self.warned:
            self.warned = True
            print("[vram][WARN] reserved memory exceeded budget; lower --max-length or raise --grad-accum, "
                  "and disable 'CUDA Sysmem Fallback Policy' in NVIDIA Control Panel so overflow fails fast instead of crawling.")


def token_len(tok, messages):
    text = tok.apply_chat_template(messages, tokenize=False)  # template already contains <|begin_of_text|>
    return len(tok(text, add_special_tokens=False)["input_ids"])


def to_prompt_completion(ex):
    m = ex["messages"]
    return {"prompt": m[:-1], "completion": [m[-1]]}


def check_masking(trainer, tok):
    try:
        batch = trainer.data_collator([trainer.train_dataset[0]])
        ids, labels = batch["input_ids"][0], batch["labels"][0]
        sup = labels != -100
        print(f"[mask] supervised tokens: {int(sup.sum())} / {len(ids)}")
        print(f"[mask] first supervised tokens: {tok.decode(ids[sup][:25])!r}")
        print(f"[mask] last supervised tokens : {tok.decode(ids[sup][-6:])!r}")
        if sup.sum() > 0.9 * len(ids):
            print("[mask][WARN] >90% of tokens supervised - prompt masking does NOT look active!")
    except Exception as e:  # never block training on the diagnostic
        print(f"[mask] diagnostic skipped: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="finetune/data/train.jsonl")
    ap.add_argument("--val", default="finetune/data/val.jsonl")
    ap.add_argument("--out", default="finetune/output/trace_llama3.1_lora")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--eval-steps", type=int, default=25)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required.")
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024 ** 3
    print(f"GPU: {props.name} ({total_gb:.2f} GiB), torch {torch.__version__}")
    torch.cuda.set_per_process_memory_fraction(min(0.97, (VRAM_BUDGET_GB + 0.5) / total_gb))
    torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Compute dtype: {'bf16' if use_bf16 else 'fp16'}")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token  # <|eot_id|> is also fine; completion mask protects labels
    tok.padding_side = "right"

    ds = load_dataset("json", data_files={"train": a.train, "validation": a.val})
    ds = ds.map(lambda ex: {"n": token_len(tok, ex["messages"])})
    for split in ds:
        n = sorted(ds[split]["n"])
        print(f"[len] {split}: n={len(n)} p50={n[len(n) // 2]} p95={n[int(len(n) * .95)]} max={n[-1]}")
    before = {s: len(ds[s]) for s in ds}
    ds = ds.filter(lambda ex: ex["n"] <= a.max_length)
    for s in ds:
        if len(ds[s]) < before[s]:
            print(f"[len] dropped {before[s] - len(ds[s])} over-length {s} samples (> {a.max_length} tokens)")
    print("[template] rendered example (check system header + date line match your Ollama TEMPLATE):")
    print(tok.apply_chat_template(ds["train"][0]["messages"], tokenize=False)[:420].replace("\n", "\\n"))
    ds = ds.map(to_prompt_completion, remove_columns=ds["train"].column_names)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map={"": 0},
                                                 dtype=dtype, attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    cfg = SFTConfig(
        output_dir=a.out, per_device_train_batch_size=a.bs, per_device_eval_batch_size=1,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=10, num_train_epochs=a.epochs, max_grad_norm=0.3, weight_decay=0.0,
        bf16=use_bf16, fp16=not use_bf16, optim="paged_adamw_8bit",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=a.max_length, packing=False, completion_only_loss=True,
        eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps", save_steps=a.eval_steps,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=5, report_to="none", seed=a.seed, dataloader_num_workers=0, dataset_num_proc=None,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["validation"],
                         processing_class=tok,
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience), VramGuard(VRAM_BUDGET_GB)])
    check_masking(trainer, tok)
    trainer.train()

    final = os.path.join(a.out, "final_adapter")
    os.makedirs(final, exist_ok=True)
    trainer.model.save_pretrained(final)
    tok.save_pretrained(final)
    print(f"Saved best adapter to {final}")
    print(f"Peak reserved VRAM: {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GiB")


if __name__ == "__main__":
    main()
