"""Fills the data tables of README.md from data/stats.json (run after src/prepare.py)."""
import json
s = json.load(open("data/stats.json", encoding="utf8"))
table = lambda k: "| Rule | Removed | Left |\n|---|---:|---:|\n" + "\n".join(f"| {r['rule']} | {r['removed']:,} | {r['left']:,} |" for r in s[k])
row = lambda n: f"| `data/{n}.jsonl` | {s[n]['rows']:,} | {s[n]['no_entities']:,} | {s[n]['entities']['PER']:,} | {s[n]['entities']['ORG']:,} | {s[n]['entities']['LOC']:,} |"
text = open("README.template.md", encoding="utf8").read()
for k in ("validation_rules", "train_leakage", "train_filters"): text = text.replace("{{" + k + "}}", table(k))
for n in ("train", "train_unfiltered", "validation"): text = text.replace("{{row_" + n + "}}", row(n))
text = text.replace("{{pool}}", f"{s['train_filters'][-1]['left']:,}")
open("README.md", "w", encoding="utf8", newline="\n").write(text)
