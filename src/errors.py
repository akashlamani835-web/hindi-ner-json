"""Sorts every mistake of one system into kinds, counts them, and writes a
sample for reading by hand to results/errors_<name>.md.

Kinds, decided per predicted or gold entity that is not an exact match:
  type        same text, other type
  boundary    same type, text overlaps (one contains part of the other)
  both        text overlaps and type differs
  missed      gold entity with no overlapping prediction
  spurious    prediction with no overlapping gold entity, text is in the sentence
  not_copied  prediction whose text does not occur in the sentence
  invalid     the whole output is not valid JSON in the required format
"""
import argparse, collections, json, random, sys

from common import entities, load_split
from scorer import bag, norm, parse, read_predictions


def overlap(a, b):
    a, b = a.split(), b.split()
    return bool(set(a) & set(b))


def kinds(sentence, gold, pred):
    if pred is None:
        return [("invalid", None, None)] if gold else [("invalid", None, None)]
    g, p, out = list(bag(gold).elements()), list(bag(pred).elements()), []
    for k in list(g):
        if k in p: g.remove(k); p.remove(k)
    used = set()
    for pt, ptext in p:
        if f" {ptext} " not in f" {norm(sentence)} ":
            out.append(("not_copied", None, (pt, ptext))); continue
        match = next((i for i, (gt, gtext) in enumerate(g) if i not in used and overlap(ptext, gtext)), None)
        if match is None:
            out.append(("spurious", None, (pt, ptext))); continue
        used.add(match); gt, gtext = g[match]
        out.append(("type" if gtext == ptext else "boundary" if gt == pt else "both", (gt, gtext), (pt, ptext)))
    out += [("missed", g[i], None) for i in range(len(g)) if i not in used]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="results/<name>.jsonl")
    ap.add_argument("--zip", default="raw/hi.zip")
    ap.add_argument("--sample", type=int, default=40)
    a = ap.parse_args()
    rows = load_split(a.zip, "test")
    outs = read_predictions(f"results/{a.name}.jsonl")
    per, counts, by_type = [], collections.Counter(), collections.Counter()
    for i, (r, o) in enumerate(zip(rows, outs)):
        s = " ".join(r["words"]); k = kinds(s, entities(r["words"], r["ner"]), parse(o))
        if k: per.append((i, s, k, o))
        for kind, g, p in k:
            counts[kind] += 1; by_type[(kind, (g or p or ("-",))[0])] += 1
    lines = [f"# Mistakes of `{a.name}` on the test split", "", f"Sentences with at least one mistake: {len(per)} of {len(rows)}", "",
             "| Kind | Count | PER | ORG | LOC |", "|---|---:|---:|---:|---:|"]
    for kind, n in counts.most_common():
        lines.append(f"| {kind} | {n} | {by_type[(kind, 'PER')]} | {by_type[(kind, 'ORG')]} | {by_type[(kind, 'LOC')]} |")
    lines += ["", f"## {a.sample} sentences sampled with seed 0, for reading", ""]
    for i, s, k, o in random.Random(0).sample(per, min(a.sample, len(per))):
        lines += [f"**Row {i}.** {s}", ""]
        for kind, g, p in k:
            lines.append(f"* {kind}: gold {g[1] + ' (' + g[0] + ')' if g else '-'} | predicted {p[1] + ' (' + p[0] + ')' if p else '-'}")
        if any(x[0] == "invalid" for x in k): lines.append(f"* raw output: `{o[:300]}`")
        lines.append("")
    open(f"results/errors_{a.name}.md", "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    json.dump({"counts": dict(counts), "sentences_with_mistakes": len(per)}, open(f"results/errors_{a.name}.json", "w"), indent=1)
    print(dict(counts.most_common()))


if __name__ == "__main__":
    main()
