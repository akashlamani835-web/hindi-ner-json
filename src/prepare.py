"""Builds data/train.jsonl, data/train_unfiltered.jsonl, data/validation.jsonl
and data/stats.json. Every rule and its row count is written to stats.json.

The test split is used for one thing only: removing its sentences from the
training and validation data. No rule or threshold was chosen by looking at
test labels."""
import argparse, collections, json, random

from common import entities, key, load_split, spans, to_json

FUNCTION_WORDS = set("के का की को में से ने और तथा एवं व पर है हैं था थे थी कि यह वह ये वे इस उस भी ही तो या जो".split())
PUNCT = set("। ? ! ; : , | ' \" ( ) [ ] { } - – — / . ‘ ’ “ ”".split())
N = 6  # n-gram size for near-duplicates


def grams(words):
    return {tuple(words[i:i + N]) for i in range(len(words) - N + 1)}


class Near:
    """Flags a row sharing at least half of its 6-grams (or of the other
    sentence's 6-grams) with any reference sentence."""
    def __init__(self, rows):
        self.index, self.size = collections.defaultdict(set), []
        for i, r in enumerate(rows):
            g = grams(r["words"]); self.size.append(len(g))
            for q in g: self.index[q].add(i)

    def hit(self, words):
        g = grams(words)
        c = collections.Counter(i for q in g for i in self.index.get(q, ()))
        return any(n >= 0.5 * min(len(g), self.size[i]) for i, n in c.items())


def drop(rows, test, name, log, examples=None):
    keep = []
    gone = []
    for r in rows:
        (gone if test(r) else keep).append(r)
    log.append({"rule": name, "removed": len(gone), "left": len(keep)})
    print(f"{name:58} removed {len(gone):7}  left {len(keep):7}", flush=True)
    if examples is not None:
        examples[name] = [{"sentence": " ".join(r["words"]), "entities": r["ents"]} for r in random.Random(1).sample(gone, min(12, len(gone)))]
    return keep


def unlabelled_counts(rows, wanted, longest):
    """How often each wanted surface form occurs with no label on any token.
    Occurrences inside a longer entity are not counted: the surname in a full
    name says nothing about whether the surname alone is an entity."""
    c = collections.Counter()
    for r in rows:
        w, t = r["words"], r["ner"]
        for i in range(len(w)):
            for j in range(i, min(i + longest, len(w))):
                if t[j] != "O": break
                s = " ".join(w[i:j + 1])
                if s in wanted: c[s] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="raw/hi.zip")
    ap.add_argument("--train-size", type=int, default=16000)
    ap.add_argument("--val-size", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    data = {s: load_split(a.zip, s) for s in ("train", "val", "test")}
    for s in data:
        for i, r in enumerate(data[s]):
            r["id"], r["key"] = f"{s}-{i}", key(r["words"])
            if s != "test": r["ents"] = entities(r["words"], r["ner"])
    stats, ex = {"rows": {s: len(v) for s, v in data.items()}}, {}
    tkeys, tnear = {r["key"] for r in data["test"]}, Near(data["test"])

    print("-- validation"); log = stats["validation_rules"] = []
    val = drop(data["val"], lambda r: r["key"] in tkeys, "same sentence as a test row", log)
    val = drop(val, lambda r: tnear.hit(r["words"]), "near-duplicate of a test row", log)
    seen = set(); val = drop(val, lambda r: r["key"] in seen or seen.add(r["key"]), "duplicate inside validation", log)

    print("-- train, leakage"); log = stats["train_leakage"] = []
    vkeys, vnear = {r["key"] for r in val}, Near(val)
    tr = drop(data["train"], lambda r: r["key"] in tkeys, "same sentence as a test row", log)
    tr = drop(tr, lambda r: tnear.hit(r["words"]), "near-duplicate of a test row", log)
    tr = drop(tr, lambda r: r["key"] in vkeys, "same sentence as a validation row", log)
    tr = drop(tr, lambda r: vnear.hit(r["words"]), "near-duplicate of a validation row", log)
    pool = list(tr)  # the unfiltered pool of the ablation

    print("-- train, label noise"); log = stats["train_filters"] = []
    sig = collections.defaultdict(set)
    for r in tr: sig[r["key"]].add(tuple(sorted((e["type"], key(e["text"].split())) for e in r["ents"])))
    tr = drop(tr, lambda r: len(sig[r["key"]]) > 1, "copies of one sentence with different entities", log, ex)
    seen = set(); tr = drop(tr, lambda r: r["key"] in seen or seen.add(r["key"]), "duplicate, first copy kept", log)
    tr = drop(tr, lambda r: not 4 <= len(r["words"]) <= 60, "shorter than 4 or longer than 60 tokens", log, ex)

    def bad_edge(r):
        for s, e, _ in spans(r["words"], r["ner"]):
            w = r["words"]
            if w[s] in FUNCTION_WORDS or w[e - 1] in FUNCTION_WORDS or w[s] in PUNCT or w[e - 1] in PUNCT: return True
        return False
    tr = drop(tr, bad_edge, "entity starts or ends with a function word or punctuation", log, ex)
    tr = drop(tr, lambda r: any(e - s > 8 or any(w in ("।", "?", "!", ";") for w in r["words"][s:e]) for s, e, _ in spans(r["words"], r["ner"])),
              "entity longer than 8 tokens or crossing a sentence end", log, ex)

    # Corpus statistics per surface form: how often it is labelled when it occurs, and as what.
    types = collections.defaultdict(collections.Counter)
    for r in tr:
        for e in r["ents"]: types[e["text"]][e["type"]] += 1
    wanted = {s for s, c in types.items() if sum(c.values()) >= 5}
    plain = unlabelled_counts(tr, wanted, 5)
    occ = {s: plain[s] + sum(types[s].values()) for s in wanted}
    rate = {s: sum(types[s].values()) / occ[s] for s in wanted if occ[s] >= 20}
    major = {s: types[s].most_common(1)[0] for s in wanted}
    common_noun = {s for s, v in rate.items() if v < 0.10}
    surely = {s for s, v in rate.items() if v >= 0.80 and occ[s] >= 50}
    fixed = {s: t for s, (t, n) in major.items() if sum(types[s].values()) >= 20 and n / sum(types[s].values()) >= 0.95}
    stats["surface_forms"] = {"labelled under 10% of the time": len(common_noun), "labelled at least 80% of the time": len(surely),
        "one type at least 95% of the time": len(fixed),
        "examples_common": sorted(common_noun, key=lambda s: -sum(types[s].values()))[:40]}
    tr = drop(tr, lambda r: any(e["text"] in common_noun for e in r["ents"]), "labels a word that is an entity under 10% of the time", log, ex)
    tr = drop(tr, lambda r: any(fixed.get(e["text"], e["type"]) != e["type"] for e in r["ents"]), "type differs from the type that form has 95% of the time", log, ex)

    def missed(r):
        w, t = r["words"], r["ner"]
        return any(" ".join(w[i:i + n]) in surely for n in range(1, 6) for i in range(len(w) - n + 1) if all(x == "O" for x in t[i:i + n]))
    tr = drop(tr, missed, "leaves out a form that is an entity 80% of the time", log, ex)

    rng = random.Random(a.seed)
    train, unf, v = rng.sample(tr, a.train_size), rng.sample(pool, a.train_size), rng.sample(val, a.val_size)
    for name, rows in (("train", train), ("train_unfiltered", unf), ("validation", v)):
        assert not any(r["key"] in tkeys or tnear.hit(r["words"]) for r in rows)
        with open(f"data/{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "sentence": " ".join(r["words"]), "output": to_json(r["ents"])}, ensure_ascii=False) + "\n")
        c = collections.Counter(e["type"] for r in rows for e in r["ents"])
        stats[name] = {"rows": len(rows), "no_entities": sum(not r["ents"] for r in rows), "entities": dict(c), "avg_tokens": round(sum(len(r["words"]) for r in rows) / len(rows), 2)}
        print(name, stats[name])
    json.dump(stats, open("data/stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(ex, open("data/rule_examples.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
