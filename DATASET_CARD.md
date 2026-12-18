# Dataset card: naamapadam (Hindi) as JSON, test leakage removed, noisy labels filtered

* **Files:** `data/train.jsonl` (16,000 rows), `data/train_unfiltered.jsonl` (16,000 rows, the ablation), `data/validation.jsonl` (1,000 rows), `data/stats.json`, `data/rule_examples.json`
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
| train | 16,000 | 1,777 | 11,103 | 9,235 | 10,791 |
| train_unfiltered | 16,000 | 1,610 | 12,342 | 10,952 | 11,449 |
| validation | 1,000 | 99 | 861 | 733 | 772 |
