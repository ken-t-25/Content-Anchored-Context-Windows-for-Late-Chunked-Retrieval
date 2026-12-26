"""Cross-check the official run, then produce the ledger and paired explore diagnostics."""
import gzip
import json
from collections import defaultdict

from screen import (CONTROLS, VARIANTS, ROLE, bon, digest, evaluate, load_part,
                    m, pretty, stats, write_once)

ROOT = ROLE / "artifacts"
SELECTED = "lead"
FIELDS = ("ndcg10", "recall10", "hit1", "tokens")
COST = ("targets", "windows", "tokens", "active")


def load(name):
    path = ROOT / name
    report = json.loads((path / "metrics.json").read_bytes())
    data = gzip.decompress((path / "per_query.jsonl.gz").read_bytes())
    assert report["per_query_sha256"] == digest(data)
    return report, list(map(json.loads, data.splitlines()))


def bucket(gap):
    if gap is None:
        return "single"
    for edge in (0.01, 0.025, 0.05):
        if gap <= edge:
            return f"to{edge}"
    return "over0.05"


def compare(rows, cand, ref, ix):
    a = [cand[i]["candidate"] for i in ix]
    b = [ref[i]["candidate"] for i in ix]
    diff = [u["ndcg10"] - v["ndcg10"] for u, v in zip(a, b, strict=True)]
    out = dict(n=len(ix), ndcg_delta=sum(diff) / len(ix),
               wins=sum(d > 0 for d in diff), losses=sum(d < 0 for d in diff))
    for field in ("recall10", "hit1", "doc_hit"):
        out[field] = [sum(t[field] for t in series) for series in (a, b)]
        out[field] += [sum(p[field] > q[field] for p, q in zip(u, v, strict=True))
                       for u, v in ((a, b), (b, a))]
    top_pairs = [(cand[i]["ranking"][0], ref[i]["ranking"][0]) for i in ix]
    out["top_changed"] = sum(p != q for p, q in top_pairs)
    out["top_doc_changed"] = sum(m.doc(p) != m.doc(q) for p, q in top_pairs)
    if len(ix) == len(rows):
        out["ci95"] = evaluate.interval(diff, [r["source"] for r in rows])
    return out


def audit():
    bon.check_rules(ROLE.parents[1])
    rows = load_part("explore")
    report, official = load("final")
    assert report["submission"] == bon.candidate_id(ROLE.parents[1], "A1")
    _, selected = load(SELECTED)
    groups = defaultdict(list)
    independent = []
    for i, (row, run, rec) in enumerate(zip(rows, official, selected, strict=True)):
        assert row["qid"] == rec["qid"] and row["source"] == rec["source"]
        assert all(run[k] == rec[k] for k in ("qid", "source", "ranking", "requested"))
        assert all(rec["candidate"][k] == val for k, val in run["candidate"].items())
        top = row["x"]["seeds"]
        independent.append(dict(ranking=top, candidate=stats(row, top, [])))
        first = m.doc(top[0])
        gap = bucket(rec["gap"])
        correct = "right" if first == row["source"] else "wrong"
        repeat = "repeat" if first == m.doc(top[1]) else "distinct"
        for key in ("all", gap, correct, repeat, gap + "-" + correct):
            groups[key].append(i)
    result = {"independent": {"all": compare(rows, selected, independent, groups["all"])}}
    ledger = []
    for name in (*CONTROLS, *VARIANTS):
        summary, records = load(name)
        for rec, base in zip(records, selected, strict=True):
            assert all(rec[k] == base[k] for k in ("qid", "source", "requested"))
            assert all(rec["candidate"][k] == base["candidate"][k] for k in COST)
        values = summary["metrics"]
        assert all(values[k] == sum(r["candidate"][k] for r in records) / len(rows)
                   for k in FIELDS)
        if name in CONTROLS:
            result[name] = {key: compare(rows, selected, records, ix)
                            for key, ix in groups.items()}
        tag = "final" if name == SELECTED else name
        if tag == "final":
            assert all(values[k] == v for k, v in report["metrics"]["candidate"].items())
        kind = "control" if name in CONTROLS else ("primary" if tag == "final" else "variant")
        ledger.append(dict(name=tag, kind=kind, evidence=f"artifacts/{tag}/metrics.json",
                           **{k: values[k] for k in FIELDS}))
    write_once(ROOT/"paired.json", pretty(result))
    write_once(ROOT/"ledger.json", pretty(ledger))
    print("Checked", len(rows), "queries and", len(ledger), "settings")
    for key, pairs in result.items():
        print(key, pairs["all"])


if __name__ == "__main__":
    audit()
