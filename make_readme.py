"""Builds README.md from README.template.md, data/stats.json and the files in
results/ and runs/. Every number in the report comes from those files."""
import json, os, re, subprocess, sys

s = json.load(open("data/stats.json", encoding="utf8"))
J = lambda p: json.load(open(p, encoding="utf8")) if os.path.exists(p) else None
table = lambda k: "| Rule | Removed | Left |\n|---|---:|---:|\n" + "\n".join(f"| {r['rule']} | {r['removed']:,} | {r['left']:,} |" for r in s[k])
row = lambda n: f"| `data/{n}.jsonl` | {s[n]['rows']:,} | {s[n]['no_entities']:,} | {s[n]['entities']['PER']:,} | {s[n]['entities']['ORG']:,} | {s[n]['entities']['LOC']:,} |"
f = lambda x: f"{x:.3f}"

SYSTEMS = [("base_test_zero", "Base model, zero-shot"), ("base_test_few", "Base model, 4-shot (**baseline**)"),
           ("filtered_s1", "LoRA, filtered data, seed 1, Colab (**submitted** `predictions.jsonl`)"),
           ("filtered_s1_here_fixed", "LoRA, filtered data, seed 1, re-run on Kaggle"),
           ("filtered_s2_fixed", "LoRA, filtered data, seed 2, Kaggle"),
           ("unfiltered_s1_fixed", "LoRA, unfiltered data, seed 1, Kaggle (ablation)")]
RUNS = ["filtered_s1", "filtered_s2", "unfiltered_s1"]
COST = [("base_test_zero", "Base model, zero-shot"), ("base_test_few", "Base model, 4-shot"), ("filtered_s1", "LoRA, seed 1 (Colab)"),
        ("filtered_s1_here", "LoRA, seed 1 (Kaggle)"), ("filtered_s2", "LoRA, seed 2 (Kaggle)"), ("unfiltered_s1", "LoRA, unfiltered (Kaggle)")]


def results_table():
    out = ["| System | PER F1 | ORG F1 | LOC F1 | P | R | **F1** | 95% interval | Invalid outputs |", "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for key, name in SYSTEMS:
        r = J(f"results/{key}.score.json")
        if not r: continue
        out.append(f"| {name} | {f(r['PER']['f1'])} | {f(r['ORG']['f1'])} | {f(r['LOC']['f1'])} | {f(r['ALL']['p'])} | {f(r['ALL']['r'])} | **{f(r['ALL']['f1'])}** | {f(r['ci95'][0])} to {f(r['ci95'][1])} | {r['invalid']} ({r['invalid'] / r['n']:.1%}) |")
        if key.startswith("base"):
            l = J(f"results/{key}_lenient.score.json")
            out.append(f"| {name}, lenient view (code fence removed) | {f(l['PER']['f1'])} | {f(l['ORG']['f1'])} | {f(l['LOC']['f1'])} | {f(l['ALL']['p'])} | {f(l['ALL']['r'])} | {f(l['ALL']['f1'])} | {f(l['ci95'][0])} to {f(l['ci95'][1])} | {l['invalid']} ({l['invalid'] / l['n']:.1%}) |")
    return "\n".join(out)


def paired(a, b):
    """Paired bootstrap of F1(a) - F1(b) over test sentences."""
    sys.path.insert(0, "src")
    from common import entities, load_split
    from scorer import bootstrap, read_predictions, score
    gold = [entities(r["words"], r["ner"]) for r in load_split("raw/hi.zip", "test")]
    ra, pa = score(gold, read_predictions(f"results/{a}.jsonl")); rb, pb = score(gold, read_predictions(f"results/{b}.jsonl"))
    lo, hi = bootstrap(pa, pb)
    return f"{ra['ALL']['f1'] - rb['ALL']['f1']:+.3f} (95% interval {lo:+.3f} to {hi:+.3f})"


def comparisons():
    have = lambda k: os.path.exists(f"results/{k}.jsonl")
    out = []
    for a, b, what in (("filtered_s1", "base_test_few", "Fine-tuned (seed 1, Colab) minus baseline"),
                       ("filtered_s1_here_fixed", "base_test_few", "Fine-tuned (seed 1, Kaggle) minus baseline"),
                       ("filtered_s2_fixed", "base_test_few", "Fine-tuned (seed 2, Kaggle) minus baseline"),
                       ("filtered_s1_here_fixed", "unfiltered_s1_fixed", "**Ablation:** filtered minus unfiltered data, seed 1, same machine"),
                       ("filtered_s2_fixed", "unfiltered_s1_fixed", "Filtered (seed 2) minus unfiltered (seed 1), same machine"),
                       ("filtered_s1_here_fixed", "filtered_s2_fixed", "Seed 1 minus seed 2, same data, same machine"),
                       ("filtered_s1", "filtered_s1_here_fixed", "Control: the same seed 1 adapter, Colab minus Kaggle")):
        if have(a) and have(b): out.append(f"| {what} | {paired(a, b)} |")
    return "| Difference in overall F1 | Value |\n|---|---|\n" + "\n".join(out)


def training_table():
    out = ["| Run | Train rows | GPU | Training time | Peak GPU memory | Validation loss by step | Chosen checkpoint |", "|---|---:|---|---:|---:|---|---|"]
    for key in RUNS:
        t = J(f"runs/{key}/training_log.json")
        if not t: continue
        ev = ", ".join(f"{x['step']}: {x['eval_loss']:.4f}" for x in t["log"] if "eval_loss" in x)
        out.append(f"| {key} | {t['train_rows']:,} | {t['gpu']} | {t['train_seconds'] / 60:.0f} min | {t['peak_gpu_gb']} GB | {ev} | {t['best_checkpoint']} |")
    return "\n".join(out)


def train_loss(key):
    t = J(f"runs/{key}/training_log.json")
    return ", ".join(f"{x['step']}: {x['loss']:.3f}" for x in t["log"] if "loss" in x and "eval_loss" not in x)[:2000] if t else ""


def cost_table():
    out = ["| System | Tokens per test sentence (sentence only) | Test split, whole run | Outputs cut at 512 tokens |", "|---|---:|---:|---:|"]
    for key, name in COST:
        m = J(f"results/{key}.jsonl.meta.json")
        if m: out.append(f"| {name} | {m['avg_sentence_tokens']} | {m['seconds'] / 60:.1f} min on {m['gpu']} | {m['hit_length_limit']} |")
    return "\n".join(out)


def error_tables():
    out = []
    for key in ("base_test_few", "filtered_s1"):
        e = J(f"results/errors_{key}.json")
        if not e: continue
        out.append(f"**{key}** ({e['sentences_with_mistakes']} of 867 sentences have at least one mistake)\n\n| Kind (automatic) | Count |\n|---|---:|\n" + "\n".join(f"| {k} | {n} |" for k, n in sorted(e["counts"].items(), key=lambda x: -x[1])))
    return "\n\n".join(out)


def reading():
    p = subprocess.run([sys.executable, "results/error_reading_filtered_s1.py"], capture_output=True, text=True, encoding="utf-8")
    lines = p.stdout.strip().splitlines()
    return lines[0] + ":\n\n| Count | Kind |\n|---:|---|\n" + "\n".join(f"| {l[:3].strip()} | {l[5:].strip()} |" for l in lines[1:])


def verdict():
    sys.path.insert(0, "src")
    from common import entities, load_split
    from scorer import bootstrap, read_predictions, score
    gold = [entities(r["words"], r["ner"]) for r in load_split("raw/hi.zip", "test")]
    rows = []
    for run in ("filtered_s1", "filtered_s1_here_fixed", "filtered_s2_fixed"):
        if not os.path.exists(f"results/{run}.jsonl"): continue
        a, pa = score(gold, read_predictions(f"results/{run}.jsonl")); b, pb = score(gold, read_predictions("results/base_test_few.jsonl"))
        lo, hi = bootstrap(pa, pb); rows.append((run, a["ALL"]["f1"] - b["ALL"]["f1"], lo, hi))
    if not rows: return "Pending."
    ok = all(lo > 0 for _, _, lo, _ in rows)
    parts = "; ".join(f"`{r}`: {d:+.3f} (interval {lo:+.3f} to {hi:+.3f})" for r, d, lo, hi in rows)
    return ("Yes. " if ok else "Not for every run. ") + f"Gain over the 4-shot baseline, {parts}. " + ("The whole interval is above zero for every run." if ok else "")


HF_MODEL = os.environ.get("HF_MODEL", "<huggingface user>/gemma-3-1b-hindi-ner-json-lora")
DONE = all(os.path.exists(f"results/{k}.jsonl") for k, _ in SYSTEMS)
def numbers(key):
    r = J(f"results/{key}.score.json")
    return f"{r['ALL']['f1']:.3f}" if r else "?"
STATUS = "" if DONE else "**Status: in progress.** Runs whose files are not in `results/` yet are missing from the tables."
text = open("README.template.md", encoding="utf8").read()
for k in ("validation_rules", "train_leakage", "train_filters"): text = text.replace("{{" + k + "}}", table(k))
for n in ("train", "train_unfiltered", "validation"): text = text.replace("{{row_" + n + "}}", row(n))
text = text.replace("{{pool}}", f"{s['train_filters'][-1]['left']:,}")
repl = {"results_table": results_table, "comparisons": comparisons, "training_table": training_table, "cost_table": cost_table,
        "error_tables": error_tables, "reading": reading, "verdict": verdict, "status": lambda: STATUS, "hf_model": lambda: HF_MODEL if os.environ.get("HF_MODEL") else "filtered_s1",
        "f1_s1": lambda: numbers("filtered_s1"), "f1_s1_kaggle_raw": lambda: numbers("filtered_s1_here"),
        "model_link": lambda: f"[Hugging Face](https://huggingface.co/{HF_MODEL})" if os.environ.get("HF_MODEL") else "[GitHub release download](https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-filtered-s1/adapter_filtered_s1.zip)",
        "data_link": lambda: f"[Hugging Face](https://huggingface.co/datasets/{os.environ['HF_DATA']})" if os.environ.get("HF_DATA") else "[`data/`](data/)", "train_loss_filtered_s1": lambda: train_loss("filtered_s1")}
for k, fn in repl.items():
    if "{{" + k + "}}" in text: text = text.replace("{{" + k + "}}", fn())
left = re.findall(r"\{\{\w+\}\}", text)
assert not left, left
open("README.md", "w", encoding="utf8", newline="\n").write(text)
print("README.md written")
