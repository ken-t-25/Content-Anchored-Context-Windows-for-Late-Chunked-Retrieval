"""Read archived train ranks only and check the new one-hop expansion against independent counts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from latechunk.directional import one_hop


def checked(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest
    return json.loads(raw)


dev = HERE.parents[2] / "results/research-integration/mldr-development"
index = checked(dev / "data-index.json", "56f2b83ada9545936df3211b4f6ee9be2eee11d24eb67a460c8ca90dab0a1b25")
ranks = checked(dev / "colab-final-20261206/variants/naive/result.json",
                "3c399a3e00b87232aa2bb106f18750f545525ec2079fad6e3b5744c7f7f04954")
assert index["split"] == "train" and len(index["queries"]) == len(ranks["per_query"]) == 8606
order, adjacent, pos, lengths = {}, {}, {}, {}
specials, cap = 2, 1024
assert index["identity"]["tokenizer_sha256"] == json.loads((HERE / "plan/run.json").read_bytes())["encoder"]["tokenizer_sha256"]
for doc in index["documents"]:
    ids = doc["chunk_ids"]
    spans = doc["spans"]
    assert len(ids) == len(spans) and spans[0][0] == 1 and spans[-1][1]+1 == doc["wrapped_tokens"]
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    for j, key in enumerate(ids):
        lengths[key] = spans[j][1] - spans[j][0]
        order[key] = len(order)
        pos[key] = doc["doc_id"], j
        adjacent[key] = ids[max(0,j-1):j] + ids[j+1:j+2]
assert len(order) == 219987
totals = Counter()
for q in index["queries"]:
    row = ranks["per_query"][q["query_id"]]
    assert row["source_doc_id"] == q["source_doc_id"]
    seeds = row["ranking"]
    candidates, edges = one_hop(seeds, order, adjacent)
    assert len(seeds) == len(set(seeds)) == 10
    assert set(candidates) == set(seeds).union(*(adjacent[s] for s in seeds))
    reachable = set(seeds)
    skipped = 0
    for (a,b), directions in edges.items():
        assert pos[a][0] == pos[b][0] and pos[a][1]+1 == pos[b][1]
        assert all(s in seeds and {s,t} == {a,b} for s,t in directions)
        if lengths[a] + lengths[b] + specials <= cap:
            reachable.update(t for s,t in directions)
        else:
            skipped += 1
    gold, = q["relevance"]
    totals.update(queries=1, independent_hits=int(gold in seeds), expanded_hits=int(gold in candidates),
                  cap_eligible_hits=int(gold in reachable), pairs_over_cap=skipped,
                  candidates=len(candidates), ordered_pairs=len(edges))
assert totals["independent_hits"] == 7427 and totals["expanded_hits"] == 7836
assert totals["candidates"] == 86060 + 116706
print(json.dumps(dict(totals)))
