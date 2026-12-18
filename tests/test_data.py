"""Checks on the published files, written separately from prepare.py."""
import json, os, re, sys
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import pytest
from common import load_split
from scorer import parse
squash = lambda s: re.sub(r"[^\w\u0900-\u097f]+", "", s)
read = lambda n: [json.loads(l) for l in open(f"{ROOT}/data/{n}.jsonl", encoding="utf-8")]
FILES = ["train", "train_unfiltered", "validation"]


@pytest.mark.parametrize("name", FILES)
def test_no_test_sentence(name):
    test = {" ".join(r["words"]) for r in load_split(f"{ROOT}/raw/hi.zip", "test")} - {""}
    rows = [r["sentence"] for r in read(name)]
    assert not test & set(rows)
    assert not {squash(t) for t in test} & {squash(s) for s in rows}


@pytest.mark.parametrize("name", FILES)
def test_outputs_are_valid_and_copied_from_the_sentence(name):
    for r in read(name):
        for e in parse(r["output"]): assert f" {e['text']} " in f" {r['sentence']} "


def test_train_and_validation_do_not_overlap():
    v = {squash(r["sentence"]) for r in read("validation")}
    for n in FILES[:2]: assert not v & {squash(r["sentence"]) for r in read(n)}
    t = [squash(r["sentence"]) for r in read("train")]; assert len(t) == len(set(t)) == 16000
