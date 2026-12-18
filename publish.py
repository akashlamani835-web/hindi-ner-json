"""Publishes the adapter and the processed data to the Hugging Face Hub.
Needs a login first (run `hf auth login` yourself; this script never asks for a token).
Usage: python publish.py <run folder, e.g. runs/filtered_s1>"""
import json, shutil, sys, tempfile

from huggingface_hub import HfApi

RUN = sys.argv[1]
api = HfApi()
user = api.whoami()["name"]
MODEL, DATA = f"{user}/gemma-3-1b-hindi-ner-json-lora", f"{user}/naamapadam-hi-ner-json-filtered"
GIT = "https://github.com/akashlamani835-web/hindi-ner-json"
log = json.load(open(f"{RUN}/training_log.json"))
scores = json.load(open(f"results/{RUN.split('/')[-1]}.score.json"))

model_card = f"""---
base_model: google/gemma-3-1b-it
library_name: peft
license: gemma
language: [hi]
datasets: [{DATA}, ai4bharat/naamapadam]
tags: [ner, hindi, lora, json]
---
# Gemma 3 1B LoRA: Hindi named entities as JSON

Returns `{{"entities": [{{"text": ..., "type": "PER|ORG|LOC"}}]}}` for a Hindi sentence.
LoRA adapter (rank {log['args']['rank']}, all attention and MLP projections) on `google/gemma-3-1b-it`
(loaded from the ungated copy `unsloth/gemma-3-1b-it` (same licence; its weights file has the same size as Google's)), trained on {log['train_rows']:,} filtered rows of
naamapadam (Hindi) for {log['args']['epochs']} epoch, seed {log['args']['seed']}, on one {log['gpu']} in {log['train_seconds'] / 60:.0f} minutes.
Checkpoint chosen by validation loss ({log['best_validation_loss']:.4f}, {log['best_checkpoint']}); the validation set contains no test sentence.

Test split (867 hand-labelled sentences), strict scorer: F1 {scores['ALL']['f1']:.4f}
(95% bootstrap interval {scores['ci95'][0]:.4f} to {scores['ci95'][1]:.4f}), invalid outputs {scores['invalid']}/{scores['n']}.

Code, prompt, data preparation, scorer and the full report: {GIT}

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("{MODEL}")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("unsloth/gemma-3-1b-it"), "{MODEL}")
```
The exact prompt is `PROMPT` in `src/prompts.py` of the repo; reproduce the test scores with `src/predict.py --adapter {MODEL}`.
"""
data_card = f"""---
license: cc0-1.0
language: [hi]
task_categories: [token-classification, text-generation]
source_datasets: [ai4bharat/naamapadam]
pretty_name: naamapadam Hindi NER as JSON, filtered
---
# naamapadam (Hindi) as JSON, with test leakage removed and noisy labels filtered

Built by `src/prepare.py` in {GIT} from revision `9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc` of `ai4bharat/naamapadam` (config `hi`).
Each row: `id` (split and row number in the source), `sentence` (tokens joined by spaces) and `output`, the target JSON.

* `train.jsonl`: 16,000 rows after removing test and validation sentences (exact and near-duplicates) and rows caught by 8 label-noise rules.
* `train_unfiltered.jsonl`: 16,000 rows after leakage removal only (the ablation).
* `validation.jsonl`: 1,000 validation rows with the 395 rows that copy or nearly copy a test sentence removed.

Every rule and how many rows it removed is in `stats.json` and in the repo README. The labels are machine-made
(projected from English); only the source test split is hand-labelled, and it is not included here.
"""
api.create_repo(MODEL, exist_ok=True); api.create_repo(DATA, repo_type="dataset", exist_ok=True)
with tempfile.TemporaryDirectory() as d:
    for f in ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "training_log.json"):
        try: shutil.copy(f"{RUN}/{f}", d)
        except FileNotFoundError: pass
    open(f"{d}/README.md", "w", encoding="utf-8").write(model_card)
    api.upload_folder(folder_path=d, repo_id=MODEL, commit_message="Adapter and model card")
with tempfile.TemporaryDirectory() as d:
    for f in ("train.jsonl", "train_unfiltered.jsonl", "validation.jsonl", "stats.json", "rule_examples.json"): shutil.copy(f"data/{f}", d)
    open(f"{d}/README.md", "w", encoding="utf-8").write(data_card)
    api.upload_folder(folder_path=d, repo_id=DATA, repo_type="dataset", commit_message="Processed data and dataset card")
print("https://huggingface.co/" + MODEL); print("https://huggingface.co/datasets/" + DATA)
