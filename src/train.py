"""LoRA fine-tuning. The checkpoint is chosen by loss on data/validation.jsonl,
which contains no test sentence. The test split is never opened here."""
import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no downloaded kernels: same code path on every machine
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation on a 15 GB T4
import argparse, json, time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from prompts import messages


def encode(tok, row, max_len):
    user = messages(row["sentence"])
    prompt = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(user + [{"role": "assistant", "content": row["output"]}], tokenize=False)
    assert full.startswith(prompt), "chat template changes the prompt"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(full[len(prompt):].rstrip("\n"), add_special_tokens=False)["input_ids"]
    if len(p) + len(t) > max_len: return None
    return {"input_ids": p + t, "labels": [-100] * len(p) + t}


def collate(tok):
    def f(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda b, k, v: b[k] + [v] * (n - len(b[k]))
        return {"input_ids": torch.tensor([pad(b, "input_ids", tok.pad_token_id) for b in batch]),
                "labels": torch.tensor([pad(b, "labels", -100) for b in batch]),
                "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch])}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/gemma-3-1b-it")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/validation.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2, help="sentences per forward pass")
    ap.add_argument("--accum", type=int, default=8, help="forward passes per optimiser step (effective batch = batch x accum)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--evals", type=int, default=5, help="validation checks per run")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fp16", action="store_true", help="float16 autocast; weights and LoRA stay float32")
    ap.add_argument("--max-steps", type=int, default=-1, help="for timing runs only")
    ap.add_argument("--fp16-weights", action="store_true", help="keep the frozen base weights in float16 (for 4 GB GPUs); LoRA stays float32")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing, to save memory")
    a = ap.parse_args()
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    # Weights stay float32 (the T4 has no native bfloat16). With --fp16 the matrix
    # products run in float16 under autocast; src/check_precision.py checks that this is safe.
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if a.fp16_weights else torch.float32, attn_implementation="eager" if "gemma" in a.model else None)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()  # LoRA weights train in float32 whatever the base dtype
    model.print_trainable_parameters()

    def load(path):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        if a.limit: rows = rows[:a.limit]
        enc = [encode(tok, r, a.max_len) for r in rows]
        print(path, len(rows), "rows,", sum(e is None for e in enc), "too long")
        return [e for e in enc if e]
    train, val = load(a.train), load(a.val)
    steps = max(1, int(len(train) / (a.batch * a.accum) * a.epochs)) if a.max_steps < 0 else a.max_steps
    every = max(1, steps // a.evals)
    trainer = Trainer(model=model, data_collator=collate(tok), train_dataset=train, eval_dataset=val, args=TrainingArguments(
        output_dir=a.out + "/ckpt", seed=a.seed, num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum,
        per_device_eval_batch_size=a.batch, prediction_loss_only=True, warmup_steps=max(1, steps // 20), lr_scheduler_type="cosine", weight_decay=0.0, max_grad_norm=1.0,
        logging_steps=max(1, every // 5), eval_strategy="steps", eval_steps=every, save_strategy="steps", save_steps=every, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False, report_to="none", remove_unused_columns=False, fp16=a.fp16, bf16=False, max_steps=a.max_steps))
    start = time.time()
    trainer.train()
    secs = time.time() - start
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
    json.dump({"args": vars(a), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "train_seconds": round(secs, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0, "train_rows": len(train), "validation_rows": len(val),
        "best_checkpoint": os.path.basename(trainer.state.best_model_checkpoint or ""), "best_validation_loss": trainer.state.best_metric, "log": trainer.state.log_history},
        open(a.out + "/training_log.json", "w"), indent=1)
    print(f"done in {secs / 60:.1f} min, best validation loss {trainer.state.best_metric}")


if __name__ == "__main__":
    main()
