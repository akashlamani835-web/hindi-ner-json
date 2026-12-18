# Hindi named entities as JSON with a small fine-tuned model

**Status: work in progress (18 Dec 2026).** Data preparation, the scorer and the training code are done and tested. Baseline and fine-tuning results are not in yet.

Task: fine-tune an open model with fewer than 2B parameters to return
`{"entities": [{"text": ..., "type": "PER|ORG|LOC"}]}` for each Hindi sentence of
[ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) (config `hi`),
training on machine-made labels and testing on the hand-labelled test split.

Author: Akash Lamani. Resume: [link](https://drive.google.com/file/d/1BuzwhvvW1FnoEISyGKsjd_-_9rVj9kAr/view)

## The data, checked against its card

The dataset is pinned to revision `9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc` of the Hub repo.

| What the card says | What the files contain |
|---|---|
| Hindi test split: 437 rows | **867 rows**. 3 of them have no tokens at all. |
| Example row uses integer tags (`[0, 3, 0, 1, ...]`) | Tags are strings (`"B-LOC"`). Read with the label order in the loading script, the card's example would make Chicago and Washington organisations. |
| Licence CC0 | The loading script `naamapadam.py` says CC BY-NC 4.0. The card text and the Hub licence tag say CC0. |
| Test set labelled by hand | **357 validation sentences are exact copies of test sentences** (41% of the test split), and 20 training rows are too. |

Other facts from the files: tokens and tags always have the same length, no I- tag lacks a matching B-,
sentences have up to 100 tokens, 94,350 training rows have no entity, and 22,613 training rows are exact duplicates.

## How the training set was built (`src/prepare.py`)

The test split is used for one thing only: removing test sentences from everything else. No rule or threshold
was chosen by looking at test labels. Two sentences count as the same when they match after removing spaces,
punctuation, the nukta and zero-width characters. A near-duplicate shares at least half of its 6-token
sequences with the other sentence.

**Validation (used to pick the checkpoint and the baseline prompt)**

| Rule | Removed | Left |
|---|---:|---:|
| same sentence as a test row | 359 | 13,101 |
| near-duplicate of a test row | 36 | 13,065 |
| duplicate inside validation | 13 | 13,052 |

**Training data, leakage**

| Rule | Removed | Left |
|---|---:|---:|
| same sentence as a test row | 49 | 985,738 |
| near-duplicate of a test row | 480 | 985,258 |
| same sentence as a validation row | 1,909 | 983,349 |
| near-duplicate of a validation row | 11,740 | 971,609 |

**Training data, label noise** (examples of each rule are in `data/rule_examples.json`)

| Rule | Removed | Left |
|---|---:|---:|
| copies of one sentence with different entities | 6,969 | 964,640 |
| duplicate, first copy kept | 55,711 | 908,929 |
| shorter than 4 or longer than 60 tokens | 32,217 | 876,712 |
| entity starts or ends with a function word or punctuation | 23,225 | 853,487 |
| entity longer than 8 tokens or crossing a sentence end | 5,597 | 847,890 |
| labels a word that is an entity under 10% of the time | 43,611 | 804,279 |
| type differs from the type that form has 95% of the time | 6,454 | 797,825 |
| leaves out a form that is an entity 80% of the time | 53,809 | 744,016 |

The last three rules use statistics of each surface form across the training data: how often the form is
labelled when it occurs on its own, and which type it gets. An occurrence inside a longer entity does not count,
so a surname inside a full name does not make the surname alone look like an entity. 1,704 forms are labelled
less than 10% of the time (for example राज्य, देश, उन्होंने, सरकार), 2,926 forms are labelled at least 80% of
the time, and 6,829 forms have one type at least 95% of the time.

From the 744,016 rows that are left, 16,000 are sampled for training (seed 13). The ablation uses 16,000 rows
sampled from the pool before the label-noise rules (after leakage removal), so only the filtering differs.

| File | Rows | No entities | PER | ORG | LOC |
|---|---:|---:|---:|---:|---:|
| `data/train.jsonl` | 16,000 | 1,777 | 11,103 | 9,235 | 10,791 |
| `data/train_unfiltered.jsonl` | 16,000 | 1,610 | 12,342 | 10,952 | 11,449 |
| `data/validation.jsonl` | 1,000 | 99 | 861 | 733 | 772 |

## Model choice

`google/gemma-3-1b-it`: 1.0B parameters on the model card (999,885,952 in the safetensors header), Gemma licence,
which allows research use. The weights are loaded from `unsloth/gemma-3-1b-it`, an ungated copy under the same licence
whose `model.safetensors` has the same size (1,999,811,208 bytes) as Google's.

Tokens per Hindi sentence on the first 3,000 validation sentences (`src/compare_tokenizers.py`), all with exact round trips:

| Tokenizer | Vocabulary | Tokens per sentence | Tokens per word |
|---|---:|---:|---:|
| bigscience/bloomz-1b7 | 250,680 | 28.1 | 1.23 |
| **google/gemma-3-1b-it** | 262,145 | 29.0 | 1.27 |
| sarvamai/sarvam-1 (2.5B, too large) | 68,096 | 30.1 | 1.32 |
| Qwen/Qwen3.5-0.8B | 248,070 | 47.7 | 2.09 |
| meta-llama/Llama-3.2-1B-Instruct | 128,256 | 59.2 | 2.59 |
| Qwen/Qwen3-1.7B | 151,669 | 102.4 | 4.48 |
| ibm-granite/granite-4.0-1b | 100,352 | 109.7 | 4.80 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | 49,152 | 121.6 | 5.32 |
| LiquidAI/LFM2-1.2B | 64,400 | 137.5 | 6.02 |

Fewer tokens means shorter training sequences and fewer decoding steps, because the model has to copy every
entity back into its output. Gemma is almost as efficient as BLOOMZ and is a newer instruction-tuned model.

## Scorer (`src/scorer.py`)

* A predicted entity is correct when the type is equal and the text is equal after Unicode NFC and collapsing whitespace. Nothing else is normalised, so a wrong boundary is both a false positive and a false negative.
* Each sentence is a multiset: an entity that occurs twice in the gold must be predicted twice.
* An output that is not valid JSON in exactly the required format (one key `entities`, a list of objects with exactly `text` and `type`, type one of PER, ORG, LOC) counts as predicting nothing.
* The 3 empty test sentences get `{"entities": []}` without calling a model, for every system.
* Variance: 95% bootstrap intervals over sentences, and a paired bootstrap for the gain over the baseline.

## Results

Pending.

## Reproduce

```
pip install -r requirements.txt
curl -L -o raw/hi.zip https://huggingface.co/datasets/ai4bharat/naamapadam/resolve/9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc/data/hi_IndicNER_v1.0.zip
python src/prepare.py          # writes data/*.jsonl and data/stats.json
python -m pytest tests         # 27 tests
python src/scorer.py predictions.jsonl
```

`run.ipynb` runs the baseline, training and evaluation on a T4 (Colab or Kaggle).

## Tools used

Code written with Claude Code (Anthropic), which the assessment rules allow. Libraries: Hugging Face
Transformers, PEFT, Accelerate, Tokenizers, PyTorch.

## References

* Mhaske et al., 2022. Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages. arXiv:2212.10168.
* Hu et al., 2021. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
* Gemma Team, 2025. Gemma 3 Technical Report. arXiv:2503.19786.
