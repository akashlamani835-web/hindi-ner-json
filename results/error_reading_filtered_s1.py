"""Hand reading of the 40 sampled sentences in errors_filtered_s1.md.
One label per listed mistake, in the order the file lists them. Re-run to print the counts."""
import collections, re
KINDS = {
 "A": "title or role included in a person's name (न्यायमूर्ति, स्वामी, मंहत)",
 "B": "name not copied exactly (spelling changed or invented), and the gold mention then counts as missed",
 "C": "name-like non-entity: award, event, festival, scheme, product or title of a work",
 "D": "common noun or office tagged as an entity (राज्यों, विधानसभा, प्रणय)",
 "E": "gold label looks wrong or incomplete (prediction is defensible)",
 "F": "type confusion, mostly ORG vs LOC for buildings, governments and parties",
 "G": "entity missed with no wrong prediction near it",
 "H": "two neighbouring entities merged into one",
 "I": "boundary cut short or extended (part of a name, or a name plus a following word)",
 "J": "output loop: the same entity repeated until the length limit (invalid JSON)",
}
READ = {505: "C", 541: "C", 67: "DDD", 357: "C", 620: "F", 597: "IHH", 527: "BB", 422: "G", 589: "F", 475: "F",
        695: "AEAA", 306: "J", 614: "IG", 200: "C", 384: "EE", 148: "I", 732: "IE", 344: "E", 643: "E", 820: "EID",
        718: "C", 208: "I", 427: "CG", 153: "BBB", 842: "BCB", 118: "AA", 792: "DD", 451: "D", 584: "BG", 668: "CCBB",
        154: "HH", 469: "DDEE", 554: "IBB", 438: "II", 723: "C", 758: "E", 287: "F", 662: "E", 559: "HI", 629: "CC"}
if __name__ == "__main__":
    text = open("results/errors_filtered_s1.md", encoding="utf-8").read()
    listed = {int(r): len(re.findall(r"^\* (?!raw output)", block, re.M)) for r, block in re.findall(r"\*\*Row (\d+)\.\*\*(.*?)(?=\*\*Row |\Z)", text, re.S)}
    assert listed.keys() == READ.keys(), "rows differ from the sample"
    for r, n in listed.items():
        assert len(READ[r]) == n, (r, n, READ[r])
    c = collections.Counter("".join(READ.values()))
    print(f"{sum(c.values())} mistakes read in {len(READ)} sentences")
    for k, n in c.most_common(): print(f"{n:3}  {k}  {KINDS[k]}")
