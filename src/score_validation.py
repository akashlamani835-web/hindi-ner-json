"""Scores outputs against the machine-made validation labels. Used only to choose the baseline prompt."""
import json, sys
from scorer import parse, read_predictions, score
gold = [parse(json.loads(l)["output"]) for l in open("data/validation.jsonl", encoding="utf-8")]
for path in sys.argv[1:]:
    out = read_predictions(path)
    for lenient in (False, True):
        res, _ = score(gold[:len(out)], out, lenient)
        print(f"{path} {'lenient' if lenient else 'strict '}: F1 {res['ALL']['f1']:.4f}  P {res['ALL']['p']:.4f}  R {res['ALL']['r']:.4f}  invalid {res['invalid']}/{res['n']}")
