"""Prompts. The fine-tuned model always sees PROMPT. The base model is tried
with PROMPT and with the few-shot version, and the better one on validation
data is the baseline."""
import json

PROMPT = (
    "Extract the named entities from this Hindi sentence.\n"
    "Types: PER (person), ORG (organisation), LOC (location).\n"
    'Return only JSON: {"entities": [{"text": "...", "type": "PER"}]}. '
    "Copy each text exactly as it appears. If there are none, return "
    '{"entities": []}.\n'
    "Sentence: "
)


def few_shot(path="data/train.jsonl", n=4):
    """First n filtered training rows that together cover 0, 1 and several entities."""
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    size = lambda r: len(json.loads(r["output"])["entities"])
    want = [lambda r: size(r) == 3, lambda r: size(r) == 0, lambda r: size(r) == 1, lambda r: size(r) == 2]
    picked = []
    for test in want[:n]:
        picked.append(next(r for r in rows if test(r) and len(r["sentence"].split()) <= 25 and r not in picked))
    return picked


def messages(sentence, shots=()):
    out = []
    for r in shots:
        out += [{"role": "user", "content": PROMPT + r["sentence"]}, {"role": "assistant", "content": r["output"]}]
    return out + [{"role": "user", "content": PROMPT + sentence}]
