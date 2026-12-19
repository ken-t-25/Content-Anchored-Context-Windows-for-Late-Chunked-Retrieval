"""Verify official explore rankings and compute paired exploratory diagnostics."""
import gzip
import json
from collections import defaultdict

from replay import ART, HERE, bon, load_part, m, measure, paired, require
from evaluate import interval
from panel import digest, pretty, write_once


def main():
    rows = load_part("explore")
    main_run = ART / "final"
    report = json.loads((main_run / "metrics.json").read_bytes())
    official = gzip.decompress((main_run / "per_query.jsonl.gz").read_bytes())
    screen = gzip.decompress((ART / "rankings.jsonl.gz").read_bytes())
    require(report["submission"] == bon.fingerprint(HERE), "Submission mismatch")
    require(report["per_query_sha256"] == digest(official), "Corrupt official records")
    groups = defaultdict(list)
    stats, refs = [], []
    for i, (row, a, b) in enumerate(zip(rows, official.splitlines(), screen.splitlines(), strict=True)):
        trial, saved = json.loads(a), json.loads(b)
        require(row["qid"] == trial["qid"] == saved["qid"], "Different query")
        ranks, requested = saved["ranks"], trial["requested"]
        require(trial["ranking"] == ranks["final"], "Different ranking")
        require(requested == m.plan(row["x"]), "Different plan")
        stats.append(trial["candidate"])
        refs.append(measure(row, ranks["H"], requested))
        doc = m.document(ranks["H"][0])
        ids = [c for c in requested if m.document(c) == doc]
        w = m.weight(m.SELECTED, ids, row["x"]["raw"], row["local"])
        direction = "up" if w > 0.5 else "down" if w < 0.5 else "unchanged"
        groups[direction].append(i)
        if ranks["H"][0] != ranks["final"][0]:
            groups[direction + "_changed"].append(i)
    sources = [row["source"] for row in rows]
    summary = dict(
        verified=len(rows), rankings_sha256=digest(screen),
        groups={k: paired([stats[i] for i in idx], [refs[i] for i in idx])
                for k, idx in groups.items()},
        bootstrap=dict(seed=0, reps=10000, by="source_doc_id",
            **{k: interval([a[k] - b[k] for a, b in zip(stats, refs, strict=True)], sources)
               for k in ("ndcg10", "recall10", "hit1")}))
    write_once(ART / "audit" / "vs_H.json", pretty(summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
