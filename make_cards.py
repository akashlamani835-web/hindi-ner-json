"""Writes MODEL_CARD.md and DATASET_CARD.md for the GitHub copies of the adapter and the data.
The same text becomes the Hugging Face cards when publish.py runs."""
import json
GIT = "https://github.com/akashlamani835-web/hindi-ner-json"
REL = GIT + "/releases/download/adapter-filtered-s1/adapter_filtered_s1.zip"
log = json.load(open("runs/filtered_s1/training_log.json"))
sc = json.load(open("results/filtered_s1.score.json"))
open("MODEL_CARD.md", "w", encoding="utf-8", newline="\n").write(f"""# Model card: Gemma 3 1B LoRA for Hindi named entities as JSON

* **Download:** [{REL.split('/')[-1]}]({REL}) (GitHub release of this repository)
* **Base model:** `google/gemma-3-1b-it` (1.0B parameters, Gemma licence), loaded from the ungated copy `unsloth/gemma-3-1b-it` (same licence; its weights file has the same size as Google's)
* **Adapter:** LoRA rank {log['args']['rank']}, alpha {2 * log['args']['rank']}, dropout 0.05, on q/k/v/o and gate/up/down projections; 13,045,760 trainable parameters
* **Task:** return `{{"entities": [{{"text": ..., "type": "PER|ORG|LOC"}}]}}` for a Hindi sentence; the exact prompt is `PROMPT` in `src/prompts.py`
* **Training data:** `data/train.jsonl`, {log['train_rows']:,} filtered rows of naamapadam (Hindi), {log['args']['epochs']} epoch, seed {log['args']['seed']}, learning rate {log['args']['lr']}, effective batch 16
* **Hardware:** one {log['gpu']}, {log['train_seconds'] / 60:.0f} minutes, float16 autocast with float32 weights, peak {log['peak_gpu_gb']} GB
* **Checkpoint:** chosen by loss on `data/validation.jsonl` (no test sentences): {log['best_checkpoint']}, validation loss {log['best_validation_loss']:.4f}

## Test results (naamapadam Hindi test split, 867 hand-labelled sentences, strict scorer)

| Type | Precision | Recall | F1 |
|---|---:|---:|---:|
""" + "\n".join(f"| {t} | {sc[t]['p']:.3f} | {sc[t]['r']:.3f} | {sc[t]['f1']:.3f} |" for t in ("PER", "ORG", "LOC", "ALL")) + f"""

95% bootstrap interval of overall F1: {sc['ci95'][0]:.3f} to {sc['ci95'][1]:.3f}. Invalid outputs: {sc['invalid']} of {sc['n']}.

## Use

```
unzip adapter_filtered_s1.zip            # creates filtered_s1/
python src/predict.py --adapter filtered_s1 --out results/check.jsonl
python src/scorer.py results/check.jsonl
```

## Limits

Trained on machine-made labels projected from English. It also tags awards, events and festivals, rewrites rare
names when copying them, and has seen only news-style Hindi. See the error analysis in the README.
""")
st = json.load(open("data/stats.json", encoding="utf-8"))
open("DATASET_CARD.md", "w", encoding="utf-8", newline="\n").write(f"""# Dataset card: naamapadam (Hindi) as JSON, test leakage removed, noisy labels filtered

* **Files:** `data/train.jsonl` ({st['train']['rows']:,} rows), `data/train_unfiltered.jsonl` ({st['train_unfiltered']['rows']:,} rows, the ablation), `data/validation.jsonl` ({st['validation']['rows']:,} rows), `data/stats.json`, `data/rule_examples.json`
* **Source:** `ai4bharat/naamapadam`, config `hi`, revision `9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc`; licence CC0 (the dataset card and Hub tag; the loading script says CC BY-NC 4.0)
* **Built by:** `src/prepare.py` (seed 13)
* **Row format:** `id` (source split and row number), `sentence` (tokens joined by spaces), `output` (the target JSON)

## How it was built

1. Validation and training sentences that equal a test sentence, or share at least half of their 6-token sequences with one, were removed; then training sentences that match a validation sentence the same way.
2. Eight rules removed noisy training rows: conflicting copies of one sentence, duplicates, very short or long sentences, entity spans that start or end with a function word or punctuation, very long spans, forms that are rarely labelled, forms with an unusual type, and rows that leave out a form that is almost always an entity.
3. 16,000 rows were sampled from what was left, and 16,000 from the pool before step 2 for the ablation.

Every rule and how many rows it removed is in `data/stats.json` and in the README. The labels are machine-made;
only the source's test split is hand-labelled, and it is not included.

| File | Rows | No entities | PER | ORG | LOC |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(f"| {n} | {st[n]['rows']:,} | {st[n]['no_entities']:,} | {st[n]['entities']['PER']:,} | {st[n]['entities']['ORG']:,} | {st[n]['entities']['LOC']:,} |" for n in ("train", "train_unfiltered", "validation")) + "\n")
print("cards written")
