"""Verify every official output against vote1. Produce ledger and paired diagnostics."""
from collections import Counter
import gzip
import json

from replay import OUT, SEAT, check_rules, load_part, m, pretty, write_once


def read(name):
    with gzip.open(OUT / name / "per_query.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def main():
    check_rules(SEAT.parents[1])
    final = json.loads((OUT / "final" / "metrics.json").read_bytes())
    assert final["stage"] == "explore"
    ledger = []
    for name in "M MB raw1 F1 F3 F10 equal1 equal3 limited10 vote1".split():
        result = json.loads((OUT / name / "metrics.json").read_bytes())
        keys = ("ndcg10", "recall10", "hit1", "tokens")
        primary = name == "vote1"
        if primary:
            assert all(result[k] == final["metrics"]["candidate"][k] for k in keys)
        kind = "primary" if primary else "control" if name in {"M", "MB"} else "variant"
        path = "final" if primary else name
        ledger.append(dict(name=name, kind=kind, evidence=f"artifacts/{path}/metrics.json",
                           **{k: result[k] for k in keys}))
    groups = {}
    examples = {}
    rows = load_part("explore")
    for i, (row, a, b, f, v, free) in enumerate(zip(
            rows, read("final"), read("MB"), read("F1"), read("vote1"), read("M"), strict=True), 1):
        assert all(r["qid"] == row["qid"] and r["requested"] == a["requested"]
                   for r in (a, b, f, v, free))
        assert a["ranking"] == v["ranking"]
        assert all(v["metrics"][k] == value for k, value in a["candidate"].items())
        assert set(a["ranking"]) == set(b["ranking"])
        gold = row["gold"]
        paid = [c for c in a["requested"] if c in a["ranking"]]
        raw = max(paid, key=row["x"]["raw"].__getitem__)
        loc = max(paid, key=row["local"].__getitem__)
        guarded = m.doc(f["ranking"][0]) not in {m.doc(raw), m.doc(loc)}
        for ref, base in (("MB", b), ("F1", f), ("M", free)):
            p, q = a["ranking"], base["ranking"]
            better = int(p[0] == gold) - int(q[0] == gold)
            outcome = "saved" if better > 0 else "harmed" if better < 0 else "neutral"
            if better:
                examples.setdefault(ref + "_" + outcome, dict(
                    row_number=i, base_gold_rank=q.index(gold) + 1 if gold in q else None,
                    final_gold_rank=p.index(gold) + 1 if gold in p else None,
                    veto=guarded, local_is_fused=loc == f["ranking"][0],
                    raw_is_base=raw == q[0], same_top_doc=m.doc(p[0]) == m.doc(q[0])))
            for group in ("all", "veto" if guarded else "accept",
                          "agree" if raw == loc else "conflict"):
                stats = groups.setdefault(ref + "_" + group, Counter())
                stats.update(n=1, changed=int(p[0] != q[0]), saved=int(better > 0),
                             harmed=int(better < 0), same_doc_change=int(
                                 p[0] != q[0] and m.doc(p[0]) == m.doc(q[0])))
    report = dict(groups=groups, first_examples=examples)
    write_once(OUT / "vote1" / "diagnostics.json", pretty(report))
    write_once(OUT / "ledger.json", pretty(ledger))
    print(json.dumps(report, indent=2))
    for name in ("vote1", "MB", "M"):
        print(name, (OUT / name / "metrics.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
