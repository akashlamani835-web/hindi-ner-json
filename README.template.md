# Hindi named entities as JSON with a small fine-tuned model

{{status}}

Task: fine-tune an open model with fewer than 2B parameters to return
`{"entities": [{"text": ..., "type": "PER|ORG|LOC"}]}` for each Hindi sentence of
[ai4bharat/naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam) (config `hi`),
training on machine-made labels and testing on the hand-labelled test split.

Author: Akash Lamani. Resume: [Akash_Lamani_Resume.pdf](https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-filtered-s1/Akash_Lamani_Resume.pdf)

| Deliverable | Where |
|---|---|
| Fine-tuned adapter, with model card | {{model_link}} · [MODEL_CARD.md](MODEL_CARD.md). Also: [seed 2](https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-filtered_s2/adapter_filtered_s2.zip), [unfiltered ablation](https://github.com/akashlamani835-web/hindi-ner-json/releases/download/adapter-unfiltered_s1/adapter_unfiltered_s1.zip) |
| Processed training set, with dataset card | {{data_link}} · [DATASET_CARD.md](DATASET_CARD.md) |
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

{{validation_rules}}

**Training data, leakage**

{{train_leakage}}

**Training data, label noise** (examples of each rule are in `data/rule_examples.json`)

{{train_filters}}

The last three rules use statistics of each surface form across the training data: how often the form is
labelled when it occurs on its own, and which type it gets. An occurrence inside a longer entity does not count,
so a surname inside a full name does not make the surname alone look like an entity. 1,704 forms are labelled
less than 10% of the time (for example राज्य, देश, उन्होंने, सरकार), 2,926 forms are labelled at least 80% of
the time, and 6,829 forms have one type at least 95% of the time.

From the {{pool}} rows that are left, 16,000 are sampled for training (seed 13). The ablation uses 16,000 rows
sampled from the pool before the label-noise rules (after leakage removal), so only the filtering differs.

| File | Rows | No entities | PER | ORG | LOC |
|---|---:|---:|---:|---:|---:|
{{row_train}}
{{row_train_unfiltered}}
{{row_validation}}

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

{{results_table}}

Paired bootstrap over test sentences (2,000 resamples, seed 0):

{{comparisons}}

**Is the gain larger than the noise?** {{verdict}}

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
comparable with the Colab one. The raw Kaggle files are kept (`results/*_s?.jsonl`, F1 {{f1_s1_kaggle_raw}} for seed 1 with 96 invalid outputs)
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

{{training_table}}

Training loss of the main run, by step: {{train_loss_filtered_s1}}

### Cost

{{cost_table}}

Token counts are for the sentence alone with Gemma's tokenizer; the prompt adds 77 tokens. Inference is greedy
decoding in float32, batch 32, sorted by length.

### Error analysis

Every mistake is first sorted automatically (`src/errors.py`): an entity is *missed* when no prediction overlaps it,
*spurious* when it overlaps no gold entity, *boundary* or *type* when it overlaps one, and *not copied* when its text
is not in the sentence.

{{error_tables}}

Then 40 sentences with mistakes were sampled (seed 0, `results/errors_filtered_s1.md`) and every mistake in them was
read and labelled by hand (`results/error_reading_filtered_s1.py`). {{reading}}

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
python src/predict.py --adapter {{hf_model}} --out results/check.jsonl
python src/scorer.py results/check.jsonl
```

## Tools used

Code written with Claude Code (Anthropic), which the assessment rules allow. Libraries: Hugging Face
Transformers, PEFT, Accelerate, Tokenizers, PyTorch.

## References

* Mhaske et al., 2022. Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages. arXiv:2212.10168.
* Hu et al., 2021. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
* Gemma Team, 2025. Gemma 3 Technical Report. arXiv:2503.19786.
