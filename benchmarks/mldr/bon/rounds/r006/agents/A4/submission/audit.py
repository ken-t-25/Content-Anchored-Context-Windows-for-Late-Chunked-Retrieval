"""Post-fit, read-only check of the official trial and descriptive error counts."""
import gzip
import json
from collections import Counter

import method
from replay import ART, SUB, bon, digest, load_part, orders, require


def check():
    models = [json.loads(gzip.decompress((ART / "fit" / f"fold-{f}.json.gz").read_bytes()))
              for f in range(5)]
    rows = load_part("explore")
    ids = {(r["qid"], r["source"]) for r in rows}
    held = {}
    for f, model in enumerate(models):
        train = set(map(tuple, model["train"]))
        test = set(map(tuple, model["held"]))
        fitted = set(map(tuple, model["fitted"]))
        require(train | test == ids and fitted <= train, "Incomplete train/test split")
        require({s for _, s in train}.isdisjoint(s for _, s in test), "Source overlap")
        for q, _ in test:
            require(q not in held, "Repeated held query")
            held[q] = f
    require(len(held) == len(rows), "OOF coverage")
    info = json.loads((ART / "final/metrics.json").read_bytes())
    payload = gzip.decompress((ART / "final/per_query.jsonl.gz").read_bytes())
    require(digest(payload) == info["per_query_sha256"], "Official output changed")
    require(bon.fingerprint(SUB) == info["submission"], "Submission changed")
    details = [json.loads(line) for line in payload.splitlines()]
    recorded = [json.loads(line) for line in gzip.decompress(
        (ART / "rankings.jsonl.gz").read_bytes()).splitlines()]
    counts = Counter()
    for row, official, record in zip(rows, details, recorded, strict=True):
        q, x, gold = row["qid"], row["x"], row["gold"]
        require(q == official["qid"] == record["qid"], "Identity")
        k = official["requested"]
        require(k == method.plan(x), "Request")
        local = {c: row["local"][c] for c in k}
        oof = models[held[q]]["model"]["weights"]
        out = orders(x, local, oof, method._frozen_weights())
        require(out == record["ranks"] and out["final"] == official["ranking"], "Ranking")
        old, new = out["H"][0], out["OOF"][0]
        if old != new and gold in (old, new):
            first = lambda c: c in x["near"] and x["near"][c][0] == c
            last = lambda c: c in x["near"] and x["near"][c][-1] == c
            event = ("to_head" if first(new) else "from_head" if first(old) else
                     "from_tail" if last(old) else "to_tail" if last(new) else "neither")
            counts[event + ("_won" if new == gold else "_lost")] += 1
    print(json.dumps(dict(rows=len(rows), hit_swaps=dict(sorted(counts.items()))), indent=2))


if __name__ == "__main__":
    check()
