"""Entity-level scorer.

Matching rule: a predicted entity is correct when its type is equal and its text
is equal after Unicode NFC and collapsing whitespace. Nothing else is
normalised. Each sentence is scored as a multiset, so if an entity occurs twice
in the gold it has to be predicted twice, and extra copies are false positives.
An output that is not valid JSON in the exact required format counts as
predicting nothing: every gold entity in that sentence is a false negative.

--lenient is a second, clearly labelled view for the untuned baseline: it
removes a surrounding markdown code fence (```json ... ```) before parsing.
Nothing else is repaired. The main scores are always the strict ones.
"""
import argparse, collections, json, random, re, unicodedata

from common import TYPES, entities, load_split


def norm(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def parse(output, lenient=False):
    """Returns a list of entities, or None when the format is wrong."""
    if lenient and isinstance(output, str) and FENCE.match(output):
        output = FENCE.match(output).group(1)
    try:
        obj = json.loads(output)
    except (json.JSONDecodeError, TypeError, RecursionError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"entities"} or not isinstance(obj["entities"], list):
        return None
    for e in obj["entities"]:
        if not isinstance(e, dict) or set(e) != {"text", "type"}:
            return None
        if not isinstance(e["text"], str) or e["type"] not in TYPES:
            return None
    return obj["entities"]


def bag(ents):
    return collections.Counter((e["type"], norm(e["text"])) for e in ents)


def counts(gold, pred):
    """{type: [tp, fp, fn]} for one sentence."""
    g, p = bag(gold), bag(pred or [])
    out = {t: [0, 0, 0] for t in TYPES}
    for k in g.keys() | p.keys():
        hit = min(g[k], p[k])
        c = out[k[0]]
        c[0] += hit; c[1] += p[k] - hit; c[2] += g[k] - hit
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def total(per_sentence):
    out = {t: prf(*(sum(s[t][i] for s in per_sentence) for i in range(3))) for t in TYPES}
    out["ALL"] = prf(*(sum(s[t][i] for s in per_sentence for t in TYPES) for i in range(3)))
    return out


def _f1(rows):
    tp, fp, fn = (sum(r[i] for r in rows) for i in range(3))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def bootstrap(per_sentence, other=None, n=2000, seed=0):
    """95% interval of micro F1, resampling sentences. With `other`, the interval
    of the paired difference (first minus other)."""
    flat = lambda ps: [[sum(s[t][i] for t in TYPES) for i in range(3)] for s in ps]
    a, b, rng, vals = flat(per_sentence), other and flat(other), random.Random(seed), []
    for _ in range(n):
        idx = rng.choices(range(len(a)), k=len(a))
        v = _f1([a[i] for i in idx])
        vals.append(v - _f1([b[i] for i in idx]) if b else v)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def score(gold, outputs, lenient=False):
    assert len(gold) == len(outputs), (len(gold), len(outputs))
    preds = [parse(o, lenient) for o in outputs]
    per = [counts(g, p) for g, p in zip(gold, preds)]
    res = total(per)
    res["invalid"] = sum(p is None for p in preds)
    res["n"] = len(gold)
    return res, per


def read_predictions(path):
    """Each line is the JSON output itself. A line that is not valid is kept as is."""
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--baseline", help="second predictions file, for the paired difference")
    ap.add_argument("--zip", default="raw/hi.zip")
    ap.add_argument("--lenient", action="store_true", help="strip a markdown code fence first (baseline view only)")
    ap.add_argument("--json", help="also write the scores to this file")
    a = ap.parse_args()
    gold = [entities(r["words"], r["ner"]) for r in load_split(a.zip, "test")]
    res, per = score(gold, read_predictions(a.predictions), a.lenient)
    res["ci95"] = bootstrap(per)
    for t in (*TYPES, "ALL"):
        print(f"{t:4} P {res[t]['p']:.4f}  R {res[t]['r']:.4f}  F1 {res[t]['f1']:.4f}  (tp {res[t]['tp']} fp {res[t]['fp']} fn {res[t]['fn']})")
    print(f"invalid outputs {res['invalid']}/{res['n']} = {res['invalid'] / res['n']:.2%}")
    print("95%% bootstrap interval of overall F1: %.4f to %.4f" % res["ci95"])
    if a.baseline:
        base, bper = score(gold, read_predictions(a.baseline), a.lenient)
        res["gain_ci95"] = bootstrap(per, bper)
        print("F1 gain %.4f, 95%% interval %.4f to %.4f" % (res["ALL"]["f1"] - base["ALL"]["f1"], *res["gain_ci95"]))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
