# Hindi named entities as JSON with a small fine-tuned model



Task: fine-tune an open model with fewer than 2B parameters to return
`{"entities": [{"text": ..., "type": "PER|ORG|LOC"}]}` for each Hindi sentence of
[ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) (config `hi`),
training on machine-made labels and testing on the hand-labelled test split.

Author: Akash Lamani. Resume: [Akash_Lamani_Resume.pdf](https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-filtered-s1/Akash_Lamani_Resume.pdf)

| Deliverable | Where |
|---|---|
| Fine-tuned adapter, with model card | [GitHub release download](https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-filtered-s1/adapter_filtered_s1.zip) · [MODEL_CARD.md](MODEL_CARD.md). Also: [seed 2](https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-filtered_s2/adapter_filtered_s2.zip), [unfiltered ablation](https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-unfiltered_s1/adapter_unfiltered_s1.zip) |
| Processed training set, with dataset card | [`data/`](data/) · [DATASET_CARD.md](DATASET_CARD.md) |
| Test predictions (one line per test row, in test order) | [`predictions.jsonl`](predictions.jsonl) |
| Data preparation, training, evaluation code and the scorer | `src/`, `pipeline.py`, `run.ipynb` |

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

## Results on the test split (867 hand-labelled sentences)

All scores are strict (see the scorer section) and computed by `src/scorer.py` from the prediction files in `results/`.
The submitted `predictions.jsonl` is `results/filtered_s1.jsonl`, the run picked before any test score was seen
(seed 1 was planned as the main run from the start).

| System | PER F1 | ORG F1 | LOC F1 | P | R | **F1** | 95% interval | Invalid outputs |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Base model, zero-shot | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** | 0.000 to 0.000 | 864 (99.7%) |
| Base model, zero-shot, lenient view (code fence removed) | 0.292 | 0.325 | 0.353 | 0.320 | 0.319 | 0.320 | 0.294 to 0.344 | 157 (18.1%) |
| Base model, 4-shot (**baseline**) | 0.510 | 0.391 | 0.427 | 0.443 | 0.473 | **0.457** | 0.432 to 0.483 | 84 (9.7%) |
| Base model, 4-shot (**baseline**), lenient view (code fence removed) | 0.510 | 0.391 | 0.427 | 0.443 | 0.473 | 0.457 | 0.432 to 0.483 | 84 (9.7%) |
| LoRA, filtered data, seed 1, Colab (**submitted** `predictions.jsonl`) | 0.806 | 0.685 | 0.817 | 0.754 | 0.800 | **0.777** | 0.756 to 0.797 | 1 (0.1%) |
| LoRA, filtered data, seed 1, re-run on Kaggle | 0.806 | 0.685 | 0.817 | 0.754 | 0.800 | **0.777** | 0.756 to 0.797 | 1 (0.1%) |
| LoRA, filtered data, seed 2, Kaggle | 0.792 | 0.678 | 0.811 | 0.740 | 0.796 | **0.767** | 0.746 to 0.787 | 0 (0.0%) |
| LoRA, unfiltered data, seed 1, Kaggle (ablation) | 0.814 | 0.672 | 0.774 | 0.737 | 0.788 | **0.762** | 0.740 to 0.783 | 0 (0.0%) |

Paired bootstrap over test sentences (2,000 resamples, seed 0):

| Difference in overall F1 | Value |
|---|---|
| Fine-tuned (seed 1, Colab) minus baseline | +0.319 (95% interval +0.293 to +0.347) |
| Fine-tuned (seed 1, Kaggle) minus baseline | +0.319 (95% interval +0.293 to +0.347) |
| Fine-tuned (seed 2, Kaggle) minus baseline | +0.310 (95% interval +0.282 to +0.336) |
| **Ablation:** filtered minus unfiltered data, seed 1, same machine | +0.015 (95% interval +0.000 to +0.031) |
| Filtered (seed 2) minus unfiltered (seed 1), same machine | +0.005 (95% interval -0.009 to +0.020) |
| Seed 1 minus seed 2, same data, same machine | +0.010 (95% interval -0.005 to +0.025) |
| Control: the same seed 1 adapter, Colab minus Kaggle | +0.000 (95% interval +0.000 to +0.000) |

**Is the gain larger than the noise?** Yes. Gain over the 4-shot baseline, `filtered_s1`: +0.319 (interval +0.293 to +0.347); `filtered_s1_here_fixed`: +0.319 (interval +0.293 to +0.347); `filtered_s2_fixed`: +0.310 (interval +0.282 to +0.336). The whole interval is above zero for every run.

### Ablation: does the label-noise filtering help?

Only the training data differs: 16,000 rows after the eight label-noise rules, or 16,000 rows from the same pool before them
(test and validation leakage is removed from both). Same model, prompt, settings, seed and machine.

* Filtered beats unfiltered by **+0.015 F1** with seed 1 (paired 95% interval +0.000 to +0.031), and by +0.005 with seed 2 (interval -0.009 to +0.020).
* The two seeds on the same filtered data differ by 0.010 (interval -0.005 to +0.025), about as much as filtering changes the score.
* So the filtering gives a small gain that is at the edge of the noise. It is clearest for LOC (0.817 against 0.774) and ORG (0.685 against 0.672); unfiltered data is slightly better for PER (0.814 against 0.806).
* The unfiltered run has the *lowest* validation loss (0.1062 against 0.1176). The validation labels are machine-made too, so a model that learns their noise looks better on them. Validation loss on noisy labels is therefore a poor guide for comparing data choices, though it still serves to pick a checkpoint within one run.

### Runs on two machines

The seed 1 run was trained on Google Colab; the seed 2 and ablation runs were trained on Kaggle when the Colab GPU quota ran out.
Both are Tesla T4 GPUs with the same code and library versions, except PyTorch (Kaggle: 2.11.0 with CUDA 13, `logs/env_*.txt`).

On Kaggle, 3 of the 27 batches of 32 sentences came back as garbage text (starting with `â€™`) for **every** model, always the
same 96 rows (`results/kaggle_broken_rows.json`). The other 771 outputs of the seed 1 adapter were byte-identical to Colab's.
So this is an inference problem with padded batches in that setup, not a property of the models. Those 96 rows were run again
one sentence at a time (no padding) for every Kaggle system, keeping all other rows as they were (`src/predict.py --redo-rows`).
Control: after this, the seed 1 adapter's 867 Kaggle outputs are identical to its Colab outputs, so the Kaggle numbers above are
comparable with the Colab one. The raw Kaggle files are kept (`results/*_s?.jsonl`, F1 0.746 for seed 1 with 96 invalid outputs)
next to the re-run ones (`results/*_fixed.jsonl`).

### Baseline

The base model was run with two prompts, zero-shot and 4-shot (`src/prompts.py`), on 500 validation sentences;
the 4-shot prompt had the higher strict F1 (`results/baseline_choice.json`), so it is the baseline. Both are reported.
Even when told "no markdown or code fences", the zero-shot model wraps every answer in a ```json fence, so under the
strict format rule almost all of its outputs are invalid. The lenient view shows what it would score if that one
habit were forgiven. The 4-shot baseline's invalid outputs come from inventing types outside PER/ORG/LOC
(for example DATE), which the format forbids. It also returns 343 entity texts that are not in the sentence;
19 of those are copied from the 4 examples in the prompt (सुषमा स्वराज, एस जयशंकर).

### Training

LoRA rank 16, alpha 32, dropout 0.05, on all attention and MLP projections (13,045,760 trainable parameters, 1.3% of the 1.0B in the base model).
1 epoch over 16,000 rows, effective batch 16 (2 sentences per pass, 8 passes per step), learning rate 2e-4 with cosine decay
and 5% warm-up, maximum 768 tokens. Loss only on the answer tokens, not the prompt. Validation loss on the 1,000 validation
rows is checked 5 times per run; the best checkpoint is kept.

Precision: the T4 has no fast bfloat16. `src/check_precision.py` compared float16 logits on the T4 with float32 logits
on the CPU for 20 training sentences: no NaN or infinity, and the same next token at 2,518 of 2,520 positions (99.92%),
largest logit difference 0.27. So training uses float16 autocast with float32 weights and float32 LoRA parameters.
Memory: Gemma's 262,144-word vocabulary makes the output layer large. With 16 sentences per pass the logits alone
needed 1.4 GB more than the T4 had; 4 per pass ran out at step 36 on a batch of long sentences; 2 per pass with
8 passes per step fits (peak 10.4 GB). Validation computes only the loss; keeping full-vocabulary logits for
validation ran out of memory.

| Run | Train rows | GPU | Training time | Peak GPU memory | Validation loss by step | Chosen checkpoint |
|---|---:|---|---:|---:|---|---|
| filtered_s1 | 16,000 | Tesla T4 | 49 min | 10.43 GB | 200: 0.1574, 400: 0.1387, 600: 0.1263, 800: 0.1207, 1000: 0.1176 | checkpoint-1000 |
| filtered_s2 | 16,000 | Tesla T4 | 48 min | 10.48 GB | 200: 0.1601, 400: 0.1375, 600: 0.1271, 800: 0.1200, 1000: 0.1189 | checkpoint-1000 |
| unfiltered_s1 | 16,000 | Tesla T4 | 48 min | 12.43 GB | 200: 0.1489, 400: 0.1286, 600: 0.1179, 800: 0.1081, 1000: 0.1062 | checkpoint-1000 |

Training loss of the main run, by step: 40: 0.362, 80: 0.172, 120: 0.129, 160: 0.132, 200: 0.118, 240: 0.115, 280: 0.109, 320: 0.113, 360: 0.109, 400: 0.098, 440: 0.106, 480: 0.101, 520: 0.089, 560: 0.091, 600: 0.085, 640: 0.095, 680: 0.090, 720: 0.082, 760: 0.089, 800: 0.077, 840: 0.090, 880: 0.075, 920: 0.090, 960: 0.084, 1000: 0.078

### Cost

| System | Tokens per test sentence (sentence only) | Test split, whole run | Outputs cut at 512 tokens |
|---|---:|---:|---:|
| Base model, zero-shot | 28.91 | 5.0 min on Tesla T4 | 0 |
| Base model, 4-shot | 28.91 | 6.8 min on Tesla T4 | 0 |
| LoRA, seed 1 (Colab) | 28.91 | 3.5 min on Tesla T4 | 1 |
| LoRA, seed 1 (Kaggle) | 28.91 | 4.0 min on Tesla T4 | 22 |
| LoRA, seed 2 (Kaggle) | 28.91 | 3.0 min on Tesla T4 | 0 |
| LoRA, unfiltered (Kaggle) | 28.91 | 4.0 min on Tesla T4 | 7 |

Token counts are for the sentence alone with Gemma's tokenizer; the prompt adds 77 tokens. Inference is greedy
decoding in float32, batch 32, sorted by length.

### Error analysis

Every mistake is first sorted automatically (`src/errors.py`): an entity is *missed* when no prediction overlaps it,
*spurious* when it overlaps no gold entity, *boundary* or *type* when it overlaps one, and *not copied* when its text
is not in the sentence.

**base_test_few** (731 of 867 sentences have at least one mistake)

| Kind (automatic) | Count |
|---|---:|
| missed | 580 |
| spurious | 560 |
| not_copied | 343 |
| boundary | 138 |
| invalid | 84 |
| type | 61 |
| both | 46 |

**filtered_s1** (386 of 867 sentences have at least one mistake)

| Kind (automatic) | Count |
|---|---:|
| spurious | 242 |
| missed | 175 |
| boundary | 132 |
| not_copied | 55 |
| both | 43 |
| type | 31 |
| invalid | 1 |

Then 40 sentences with mistakes were sampled (seed 0, `results/errors_filtered_s1.md`) and every mistake in them was
read and labelled by hand (`results/error_reading_filtered_s1.py`). 73 mistakes read in 40 sentences:

| Count | Kind |
|---:|---|
| 12 | C  name-like non-entity: award, event, festival, scheme, product or title of a work |
| 12 | B  name not copied exactly (spelling changed or invented), and the gold mention then counts as missed |
| 11 | E  gold label looks wrong or incomplete (prediction is defensible) |
| 10 | I  boundary cut short or extended (part of a name, or a name plus a following word) |
| 9 | D  common noun or office tagged as an entity (राज्यों, विधानसभा, प्रणय) |
| 5 | H  two neighbouring entities merged into one |
| 5 | A  title or role included in a person's name (न्यायमूर्ति, स्वामी, मंहत) |
| 4 | F  type confusion, mostly ORG vs LOC for buildings, governments and parties |
| 4 | G  entity missed with no wrong prediction near it |
| 1 | J  output loop: the same entity repeated until the length limit (invalid JSON) |

What each kind needs:

* **Name-like non-entities** (awards, events, festivals, schemes: भारत रत्न, जापान ओपन, धनतेरस). The label set has no MISC type, so these should be left out. Training on sentences where such words occur with no label (the filtered data has 1,777 rows with no entity) helps; a short list of these kinds in the prompt, or a MISC class that is dropped at the end, would help more.
* **Names not copied exactly** (जावेद written as जवाहर, कोटरा as कोतरा). The model rewrites rare names. Constrained decoding that only allows substrings of the sentence would remove this whole class; a cheaper fix is to snap each output to the closest span of the sentence.
* **Gold labels that look wrong.** About 1 in 7 of the mistakes read are defensible predictions: भारत left unlabelled, साई (Sports Authority of India) labelled PER, एसएन आबिदी split into PER and ORG. The hand-labelled test set has its own noise, so small differences between systems should not be over-read.
* **Boundaries.** Names cut short (राज कुंद्रा to कुंद्रा) or extended (अंबेडकर जयंती). More training data per name pattern, or the snapping step above, would help.
* **Common nouns** (राज्यों, विधानसभा) still pass the filter when they are labelled often enough in the noisy data. A stricter labelled-rate threshold, checked on validation, is the fix.
* **Titles kept in names** (न्यायमूर्ति, स्वामी). The training labels sometimes include them (श्री नरेन्द्र मोदी); stripping a fixed list of honorifics from training targets would make the convention consistent.
* **Merged neighbours and type confusion** (महाराष्ट्र सरकार as one ORG; राष्ट्रपति भवन as ORG). These follow real ambiguity in the guidelines; they need more examples, not a rule.
* **One output loop** repeated the same entity until the 512-token limit. A repetition penalty or a maximum number of entities would stop it.

## What did not work, and limits

* The zero-shot prompt: the base model ignores "no markdown" and fences every answer (strict F1 0).
* Training with 16 or 4 sentences per pass ran out of GPU memory (details above).
* Two free Colab sessions ended in the middle of the ablation run (the first at step 574 of 1,000, the second about 40 minutes after it started), and then the free GPU quota ran out. The ablation and the second seed were run on Kaggle instead.
* On Kaggle, batched inference corrupted 3 batches out of 27 for every model; the fix and the control are described above. The first Kaggle attempt also lost its outputs because they were written outside `/kaggle/working`; only the logged scores survived, so it was run again.
* Training on the laptop's 4 GB GTX 1650 (float16 weights, gradient checkpointing, 1 sentence per pass) works but takes 57 seconds per step, about 16 hours per run, so it was not used.
* The Hugging Face Hub sign-up could not be completed (its CAPTCHA step never finished in any browser tried), so the adapters and the data are published as GitHub release files and in `data/`, with the same model and dataset cards.
* The checkpoint is chosen by validation loss on machine-made labels, which are noisy (see the ablation); validation F1 would be closer to the goal but costs a full decoding pass per check. In all three runs the last checkpoint was the best, so one epoch is probably too short.
* The label-noise rules were judged by reading their removed examples (`data/rule_examples.json`), not by a hand-labelled sample, so their precision is not measured.

## With one more week, and with a bigger GPU

One more week: hand-label 100 validation sentences to measure the label noise and tune the filter thresholds on them;
add the span-snapping step and a repetition limit; try 2 epochs and 32,000 rows; pick checkpoints by validation F1.
A bigger GPU: bfloat16, larger batches without accumulation, full fine-tuning or a 2B model, constrained decoding,
and five seeds instead of two.

## Reproduce

```
pip install -r requirements.txt
curl -L -o raw/hi.zip https://huggingface.co/datasets/ai4bharat/naamapadam/resolve/9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc/data/hi_IndicNER_v1.0.zip
python src/prepare.py          # writes data/*.jsonl and data/stats.json
python -m pytest tests         # 27 tests
python src/scorer.py predictions.jsonl
```

`run.ipynb` runs the baseline, training and evaluation on a T4 (Colab or Kaggle): setup, a precision check, then `pipeline.py`.

To reproduce the test scores from the published adapter (download and unzip it first if you use the GitHub release):

```
curl -LO https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-filtered-s1/adapter_filtered_s1.zip && unzip adapter_filtered_s1.zip
python src/predict.py --adapter filtered_s1 --out results/check.jsonl
python src/scorer.py results/check.jsonl
```

## Tools used

Code written with Claude Code (Anthropic), which the assessment rules allow. Libraries: Hugging Face
Transformers, PEFT, Accelerate, Tokenizers, PyTorch.

## References

* Mhaske et al., 2022. Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages. arXiv:2212.10168.
* Hu et al., 2021. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
* Gemma Team, 2025. Gemma 3 Technical Report. arXiv:2503.19786.
