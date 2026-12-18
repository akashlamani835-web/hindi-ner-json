"""Compares float16 logits on the GPU with float32 logits on the CPU, on
training sentences, to decide whether float16 is safe for this model."""
import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompts import messages
name = sys.argv[1] if len(sys.argv) > 1 else "unsloth/gemma-3-1b-it"
tok = AutoTokenizer.from_pretrained(name)
rows = [json.loads(l) for l in open("data/train.jsonl", encoding="utf-8")][:20]
enc = [tok(tok.apply_chat_template(messages(r["sentence"]) + [{"role": "assistant", "content": r["output"]}], tokenize=False), return_tensors="pt", add_special_tokens=False) for r in rows]
out = {}
for kind, dev in ((torch.float32, "cpu"), (torch.float16, "cuda" if torch.cuda.is_available() else "cpu")):
    m = AutoModelForCausalLM.from_pretrained(name, dtype=kind).to(dev).eval()
    with torch.inference_mode():
        out[kind] = [m(**e.to(dev)).logits[0].float().cpu() for e in enc]
    del m; torch.cuda.empty_cache()
a, b = out[torch.float32], out[torch.float16]
print("float16 sentences with NaN or inf logits:", sum(not torch.isfinite(y).all() for y in b), "of", len(b))
same = sum(int((x.argmax(-1) == y.argmax(-1)).sum()) for x, y in zip(a, b)); n = sum(x.shape[0] for x in a)
print(f"positions where float16 picks the same next token as float32: {same}/{n} = {same / n:.4%}")
print("largest absolute logit difference:", max(float((x - y).abs().nan_to_num(1e9).max()) for x, y in zip(a, b)))
