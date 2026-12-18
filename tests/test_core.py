import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
from common import entities, key, spans, to_json
from scorer import bootstrap, parse, score

W = "वाशिंगटन में रूसी व्यापार संघ".split()
G = entities(W, ["B-LOC", "O", "B-ORG", "I-ORG", "I-ORG"])


def test_conversion_matches_the_brief():
    assert G == [{"text": "वाशिंगटन", "type": "LOC"}, {"text": "रूसी व्यापार संघ", "type": "ORG"}]
    assert to_json([]) == '{"entities": []}'
    assert "वाशिंगटन" in to_json(G)


def test_adjacent_and_orphan_tags():
    assert spans(list("abc"), ["B-PER", "B-PER", "I-PER"]) == [(0, 1, "PER"), (1, 3, "PER")]
    assert spans(list("abc"), ["B-PER", "I-LOC", "I-LOC"]) == [(0, 1, "PER"), (1, 3, "LOC")]
    assert spans(list("abc"), ["I-PER", "O", "I-PER"]) == [(0, 1, "PER"), (2, 3, "PER")]


@pytest.mark.parametrize("bad", ["", "[]", "{}", "null", '{"entities": null}', '{"entities": [], "x": 1}',
    '{"entities": [{"text": "a"}]}', '{"entities": [{"text": "a", "type": "GPE"}]}',
    '{"entities": [{"text": 1, "type": "PER"}]}', '```json\n{"entities": []}\n```', '{"entities": []} ok',
    '{"entities": [{"text": "a", "type": ["PER"]}]}'])
def test_invalid_formats(bad):
    assert parse(bad) is None


def test_perfect_and_empty():
    res, _ = score([G, []], [to_json(G), '{"entities": []}'])
    assert res["ALL"]["f1"] == 1 and res["invalid"] == 0
    res, _ = score([G], ["not json"])
    assert (res["invalid"], res["ALL"]["fn"], res["ALL"]["fp"]) == (1, 2, 0)


def test_duplicates_are_a_multiset():
    e = {"text": "मोदी", "type": "PER"}
    assert score([[e, e]], [to_json([e])])[0]["PER"]["fn"] == 1
    assert score([[e]], [to_json([e, e])])[0]["PER"]["fp"] == 1


def test_wrong_type_or_boundary_is_both_fp_and_fn():
    r = score([[{"text": "भारत", "type": "LOC"}]], [to_json([{"text": "भारत", "type": "ORG"}])])[0]
    assert (r["LOC"]["fn"], r["ORG"]["fp"], r["ALL"]["tp"]) == (1, 1, 0)
    r = score([[{"text": "रूसी संघ", "type": "ORG"}]], [to_json([{"text": "संघ", "type": "ORG"}])])[0]
    assert (r["ORG"]["fp"], r["ORG"]["fn"]) == (1, 1)


def test_only_whitespace_and_unicode_form_are_normalised():
    assert score([[{"text": "रूसी संघ", "type": "ORG"}]], [to_json([{"text": " रूसी  संघ ", "type": "ORG"}])])[0]["ALL"]["f1"] == 1


def test_duplicate_key_ignores_punctuation_and_nukta():
    assert key(["सड़क", "।"]) == key(["सड़क"]) and key(["भारत"]) != key(["भारती"])


def test_bootstrap_of_identical_systems_is_zero():
    _, per = score([G] * 20, [to_json(G)] * 10 + ["x"] * 10)
    assert bootstrap(per, per, n=50) == (0, 0)
    lo, hi = bootstrap(per, n=200)
    assert lo < 2 / 3 < hi


def test_lenient_only_strips_a_code_fence():
    fenced = '```json\n{"entities": [{"text": "भारत", "type": "LOC"}]}\n```'
    assert parse(fenced) is None and parse(fenced, lenient=True) == [{"text": "भारत", "type": "LOC"}]
    assert parse('Here: {"entities": []}', lenient=True) is None
    assert score([G], [fenced.replace("भारत", "वाशिंगटन")], lenient=True)[0]["LOC"]["tp"] == 1


def test_error_kinds():
    from errors import kinds
    s = "वाशिंगटन में रूसी व्यापार संघ और मोदी"
    gold = G + [{"text": "मोदी", "type": "PER"}]
    pred = [{"text": "वाशिंगटन", "type": "ORG"}, {"text": "व्यापार संघ", "type": "ORG"}, {"text": "में", "type": "LOC"}, {"text": "दिल्ली", "type": "LOC"}]
    got = sorted(k for k, _, _ in kinds(s, gold, pred))
    assert got == ["boundary", "missed", "not_copied", "spurious", "type"]
    assert kinds(s, gold, None) == [("invalid", None, None)]
    assert kinds(s, gold, gold) == []
