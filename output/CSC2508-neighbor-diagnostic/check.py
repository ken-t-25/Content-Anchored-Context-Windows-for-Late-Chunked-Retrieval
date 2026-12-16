"""Summarize saved MLDR train rank lists. No retrieval, inference or model imports."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import comb, log2
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "results/research-integration"
DEV = ROOT / "mldr-development"
VARS = DEV / "colab-final-20261206/variants"
PHASE = ROOT / "anchor-followup-20261216"
RUNS = {
    "naive": "3c399a3e00b87232aa2bb106f18750f545525ec2079fad6e3b5744c7f7f04954",
    "local_contextual-cap1024": "80b6136305ac31c6f3f84a284a8e85ba03dbd5c9d906e6b8be087295bf3340d4",
    "content_anchored-cap4096-k8-prefix0": "5329d0069cd1c03b2fb9f06ee9cd7121f29765276bffdd946aedd372015cb56f",
    "late": "2333dd9cf45738cf43f452223b1de2d16acfb1a740f68b9a8b3c98477dffc5a4",
}


def read(path, expected):
    blob = path.read_bytes()
    assert sha256(blob).hexdigest() == expected, path
    return blob


def rank(items, chunk):
    return items.index(chunk) + 1 if chunk in items else 11


def nearby(doc, center, distance):
    return {doc[i] for i in (center - distance, center + distance) if 0 <= i < len(doc)}


def uniform_hit(n, h, a):
    """n non-gold sibling positions, h distinct siblings retrieved, a adjacent slots."""
    return 1 - comb(n - a, h) / comb(n, h)


def summarize():
    manifest = json.loads(read(DEV / "data-index.json", "56f2b83ada9545936df3211b4f6ee9be2eee11d24eb67a460c8ca90dab0a1b25"))
    assert manifest["split"] == manifest["source"]["split"] == "train"
    docs = {s["doc_id"]: s["chunk_ids"] for s in manifest["documents"]}
    loc = {x: (d, j) for d, seq in docs.items() for j, x in enumerate(seq)}
    labels = {t["query_id"]: t for t in manifest["queries"]}
    raw = read(PHASE / "17-neighbors/features.csv", "b36771dda07086edfc52b74071639cca37ff84f0587c55898ef03f3f399083c6")
    groups = {t["doc"]: t for t in csv.DictReader(raw.decode("utf-8-sig").splitlines())}
    assert len(labels) == len(docs) == len(manifest["queries"]) == 8606 and len(loc) == 219987
    assert set(docs) == set(groups) == {t["source_doc_id"] for t in labels.values()}
    runs = [json.loads(read(VARS / name / "result.json", digest)) for name, digest in RUNS.items()]
    for r in runs:
        assert r["fingerprints"] == runs[0]["fingerprints"] and r["chunks"] == len(loc)
        assert r["status"] == "complete" and r["per_query"].keys() == labels.keys()
    totals = defaultdict(Counter)
    for q, t in labels.items():
        d = t["source_doc_id"]
        seq = docs[d]
        g = int(groups[d]["gold"])
        gold = seq[g]
        assert len(t["relevance"]) == 1 and t["relevance"][gold] > 0
        lists = []
        for r in runs:
            score = r["per_query"][q]
            top = score["ranking"]
            assert score["source_doc_id"] == d and len(top) == len(set(top)) == 10 and all(x in loc for x in top)
            j = rank(top, gold)
            assert abs(score["ndcg@10"] - (1 / log2(j + 1) if j <= 10 else 0)) < 1e-10
            assert score["recall@10"] == int(j <= 10)
            lists.append(top)
        base = lists[0]
        added = set()
        for x in base:
            owner, i = loc[x]
            added.update(nearby(docs[owner], i, 1))
        added.difference_update(base)
        siblings = sum(loc[x][0] == d for x in base)
        neighbors = nearby(seq, g, 1)
        seed = next((x for x in base if x in neighbors), None)
        offset_two = bool(set(base) & nearby(seq, g, 2))
        miss = gold not in base
        assert (gold in added) == (miss and seed is not None)
        for name, other in zip(("Local", "Anchor", "Full"), lists[1:]):
            rescued = miss and gold in other
            for segment in ("all", groups[d]["segment"]):
                c = totals[segment, name]
                c["queries"] += 1
                c["independent_hits"] += not miss
                c["additional_candidates"] += len(added)
                c["misses_adjacent"] += gold in added
                c["misses_offset_two"] += miss and offset_two
                c["misses_uniform_expected"] += uniform_hit(len(seq)-1, siblings, len(neighbors)) if miss else 0
                c["rescued"] += rescued
                c["lost"] += not miss and gold not in other
                c["rescued_adjacent"] += rescued and seed is not None
                c["rescued_offset_two"] += rescued and offset_two
                c["rescued_uniform_expected"] += uniform_hit(len(seq)-1, siblings, len(neighbors)) if rescued else 0
                c["rescued_seed_above_gold"] += rescued and seed is not None and rank(other, seed) < rank(other, gold)
                c["rescued_both_top10"] += rescued and seed in other
    for (segment, name), c in sorted(totals.items()):
        row = dict(segment=segment, comparator=name)
        row.update({key: round(val, 4) for key, val in c.items()})
        yield row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use ordinary Python with assertions enabled.")
    assert uniform_hit(4, 2, 2) == 1 - 1/6 and uniform_hit(0, 0, 0) == 0
    assert nearby(list("abcd"), 0, 1) == {"b"} and nearby(list("abcd"), 2, 1) == {"b", "d"}
    data = list(summarize())
    assert len(data) == 12
    dest = HERE / "counts.csv"
    if dest.exists():
        with dest.open(encoding="utf8", newline="") as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in data]
        print("Verified all saved rows.")
    else:
        with dest.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print("Wrote", dest)
