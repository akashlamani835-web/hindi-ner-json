"""Shared helpers: loading the raw data, BIO -> JSON, text normalisation."""
import io, json, unicodedata, zipfile

REVISION = "9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc"
URL = f"https://huggingface.co/datasets/ai4bharat/naamapadam/resolve/{REVISION}/data/hi_IndicNER_v1.0.zip"
TYPES = ("PER", "ORG", "LOC")


def load_split(zip_path, split):
    """split is 'train', 'val' or 'test'. Row order is the file order."""
    with zipfile.ZipFile(zip_path) as z, z.open(f"hi_{split}.json") as f:
        return [json.loads(line) for line in io.TextIOWrapper(f, "utf-8")]


def spans(words, tags):
    """BIO tags -> [(start, end, type)]. An I- tag that does not continue an
    entity of the same type starts a new one (CoNLL convention)."""
    out = []
    for i, tag in enumerate(tags):
        if tag == "O":
            continue
        kind = tag[2:]
        if tag[0] == "I" and out and out[-1][1] == i and out[-1][2] == kind:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1, kind])
    return [tuple(s) for s in out]


def entities(words, tags):
    return [{"text": " ".join(words[a:b]), "type": t} for a, b, t in spans(words, tags)]


def to_json(ents):
    return json.dumps({"entities": ents}, ensure_ascii=False)


def key(words):
    """Aggressive key used only to find duplicates: letters, marks and digits,
    no spaces, punctuation, nukta or zero-width characters."""
    text = unicodedata.normalize("NFKD", "".join(words)).lower()
    return "".join(c for c in text if unicodedata.category(c)[0] in "LMN" and c != "़")
