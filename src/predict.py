"""Greedy decoding. Writes one output per line in row order. An empty sentence
gets {"entities": []} without calling the model; this applies to base and
fine-tuned models alike (3 test rows have no tokens)."""
import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no downloaded kernels: same code path on every machine
import argparse, json, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import load_split
from prompts import few_shot, messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/gemma-3-1b-it")
    ap.add_argument("--adapter", help="folder or Hub id of the LoRA adapter")
    ap.add_argument("--split", choices=["test", "validation"], default="test")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--zip", default="raw/hi.zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--redo-rows", help="JSON list of row numbers to run again; all other rows are copied from --keep")
    ap.add_argument("--keep", help="earlier predictions file used with --redo-rows")
    a = ap.parse_args()
    if a.split == "test": sents = [" ".join(r["words"]) for r in load_split(a.zip, "test")]
    else: sents = [json.loads(l)["sentence"] for l in open("data/validation.jsonl", encoding="utf-8")]
    if a.limit: sents = sents[:a.limit]
    tok = AutoTokenizer.from_pretrained(a.adapter or a.model, padding_side="left")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.to(dev).eval()
    shots = few_shot(n=a.shots) if a.shots else ()
    text = [tok.apply_chat_template(messages(s, shots), tokenize=False, add_generation_prompt=True) for s in sents]
    order = sorted((i for i in range(len(sents)) if sents[i].strip()), key=lambda i: len(text[i]))
    if a.redo_rows:
        redo = set(json.load(open(a.redo_rows)))
        order = [i for i in order if i in redo]
    stop = sorted({t for t in [tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>"), tok.convert_tokens_to_ids("<|im_end|>")] if isinstance(t, int) and t >= 0 and t != tok.unk_token_id})
    out, cut, start = ['{"entities": []}'] * len(sents), 0, time.time()
    if a.keep:
        out = [l.rstrip("\n") for l in open(a.keep, encoding="utf-8")]
        assert len(out) == len(sents)
    for k in range(0, len(order), a.batch):
        idx = order[k:k + a.batch]
        enc = tok([text[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, top_p=None, top_k=None, eos_token_id=stop, pad_token_id=tok.pad_token_id)
        for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            cut += not any(int(t) in stop for t in g)
            out[i] = tok.decode(g, skip_special_tokens=True).strip().replace("\r", " ").replace("\n", " ")
    secs = time.time() - start
    with open(a.out, "w", encoding="utf-8", newline="\n") as f: f.writelines(o + "\n" for o in out)
    n = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in sents]
    meta = {"args": vars(a), "rows": len(sents), "seconds": round(secs, 1), "hit_length_limit": cut, "avg_sentence_tokens": round(sum(n) / len(n), 2),
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1); print(meta)


if __name__ == "__main__":
    main()
