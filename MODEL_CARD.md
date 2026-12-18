# Model card: Gemma 3 1B LoRA for Hindi named entities as JSON

* **Download:** [adapter_filtered_s1.zip](https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-filtered-s1/adapter_filtered_s1.zip) (GitHub release of this repository)
* **Base model:** `google/gemma-3-1b-it` (1.0B parameters, Gemma licence), loaded from the ungated copy `unsloth/gemma-3-1b-it` (same licence; its weights file has the same size as Google's)
* **Adapter:** LoRA rank 16, alpha 32, dropout 0.05, on q/k/v/o and gate/up/down projections; 13,045,760 trainable parameters
* **Task:** return `{"entities": [{"text": ..., "type": "PER|ORG|LOC"}]}` for a Hindi sentence; the exact prompt is `PROMPT` in `src/prompts.py`
* **Training data:** `data/train.jsonl`, 16,000 filtered rows of naamapadam (Hindi), 1.0 epoch, seed 1, learning rate 0.0002, effective batch 16
* **Hardware:** one Tesla T4, 49 minutes, float16 autocast with float32 weights, peak 10.43 GB
* **Checkpoint:** chosen by loss on `data/validation.jsonl` (no test sentences): checkpoint-1000, validation loss 0.1176

## Test results (naamapadam Hindi test split, 867 hand-labelled sentences, strict scorer)

| Type | Precision | Recall | F1 |
|---|---:|---:|---:|
| PER | 0.784 | 0.830 | 0.806 |
| ORG | 0.661 | 0.710 | 0.685 |
| LOC | 0.797 | 0.839 | 0.817 |
| ALL | 0.754 | 0.800 | 0.777 |

95% bootstrap interval of overall F1: 0.756 to 0.797. Invalid outputs: 1 of 867.

## Use

```
unzip adapter_filtered_s1.zip            # creates filtered_s1/
python src/predict.py --adapter filtered_s1 --out results/check.jsonl
python src/scorer.py results/check.jsonl
```

## Limits

Trained on machine-made labels projected from English. It also tags awards, events and festivals, rewrites rare
names when copying them, and has seen only news-style Hindi. See the error analysis in the README.
