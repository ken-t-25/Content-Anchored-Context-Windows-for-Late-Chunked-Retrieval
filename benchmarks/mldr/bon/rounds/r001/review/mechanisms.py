"""Descriptive checks of recorded predictions. Source IDs are for evaluation only."""
import json
from collections import Counter

import numpy as np

from audit_replays import HERE, RD, bon, emit, load_part, read, read_lines, reference, require, REFERENCE
from panel import INDEX, INDEX_HASH, checked


def doc(c):
    return c.rsplit("_", 1)[0]


def identities():
    # The historical corpus catalogue is shared by all training queries.
    docs = json.loads(checked(INDEX, INDEX_HASH))["documents"]
    valid = {}
    for d in docs:
        for i,c in enumerate(d["chunk_ids"]):
            require(doc(c) == d["doc_id"] and int(c.rsplit("_",1)[1]) == i and c not in valid,
                    "Wrong document identity or order")
            valid[c] = (d["doc_id"], i)
    require(len(docs) == 8606 and len(valid) == 219987, "Wrong MLDR train corpus")
    print("Verified",len(valid),"native IDs in",len(docs),"documents")
    return valid


def analyze(stage, catalog):
    require(stage in ("explore","validation") and (HERE/(stage+"-audit.json")).is_file(),
            "Complete the audit first")
    rows = load_part(stage)
    for row in rows:
        require(row["source"] == catalog[row["gold"]][0], "Source mismatch")
        for s, group in row["x"]["near"].items():
            d, i = catalog[s]
            require(all(catalog[c][0]==d and abs(catalog[c][1]-i)<=1 for c in group),
                    "Cross-document or distant neighbor")
    out = []
    overlap = []
    for method in [*REFERENCE,*[r["seat"] for r in read(HERE/(stage+"-audit.json"))]]:
        if method in REFERENCE:
            records = (reference(method,r["x"],r["local"]) for r in rows)
        else:
            path = bon.seat(RD,method)/"artifacts/main-check" if stage=="explore" else HERE/"raw"/stage/method
            records = ((u["ranking"],u["requested"]) for u in read_lines(path,read(path/"metrics.json")))
        counts = Counter()
        costs = []
        groups = {"0":[], "1-3":[], "4+":[]}
        for r,(top,paid) in zip(rows, records,strict=True):
            x, source, gold = r["x"],r["source"],r["gold"]
            ids = [doc(c) for c in top]
            correct = ids.count(source)
            counts["doc1"] += ids[0]==source
            counts["doc10"] += bool(correct)
            counts["wrong_chunk1"] += ids[0]==source and top[0]!=gold
            counts["doc_hit_chunk_miss"] += bool(correct) and gold not in top
            counts["unique_docs"] += len(set(ids))
            counts["other_same_doc"] += correct-int(gold in top)
            counts["seed_outside"] += gold in top and gold not in x["seeds"]
            gap = x["raw"][x["seeds"][0]]-x["raw"][x["seeds"][1]]
            if gap>=.01:
                counts["large_n"] += 1
                counts["large_first_help"] += top[0]==gold and x["seeds"][0]!=gold
                counts["large_first_hurt"] += top[0]!=gold and x["seeds"][0]==gold
            if method=="A4":
                # The same document bonus cannot reverse two peers except in a rounding tie.
                common = reference("cos10", x,r["local"])[0]
                counts["peer_reversals"] += any(
                    [c for c in common if doc(c)==d and c in top] !=
                    [c for c in top if doc(c)==d and c in common] for d in set(ids))
                depth = sum(map(len,x["near"].values())) - len(x["raw"])
                category = "0" if depth==0 else "1-3" if depth<4 else "4+"
                def dcg(lst):
                    return 1/np.log2(lst.index(gold)+2) if gold in lst else 0.
                groups[category].append((dcg(top)-dcg(common),
                     int(top[0]==gold)-int(common[0]==gold),int(gold in top)-int(gold in common)))
            if method=="A3":
                full = reference("cos3",x,r["local"])[0]
                def rank(lst):
                    return lst.index(gold)+1 if gold in lst else 11
                change = rank(x["seeds"])-rank(full)
                counts[("on" if paid else "off")+("_gain" if change>0 else "_loss" if change<0 else "_same")] += 1
            costs.append(len(paid))
        if method=="A4":
            for label, values in groups.items():
                if values:
                    delta, first, found = np.array(values).T
                    overlap.append(dict(overlap=label,n=len(values),delta_ndcg=delta.mean(),
                          first_net=int(first.sum()),rescued=int((found>0).sum()),lost=int((found<0).sum())))
        n = len(rows)
        out.append(dict(method=method, n=n, doc_hit1=counts["doc1"]/n,
                        doc_hit10=counts["doc10"]/n, right_doc_wrong_first=counts["wrong_chunk1"],
                        doc_hit_chunk_miss=counts["doc_hit_chunk_miss"],
                        docs_per10=counts["unique_docs"]/n, same_doc_others=counts["other_same_doc"]/n,
                        rescued=counts["seed_outside"],large_gap_n=counts["large_n"],
                        large_gap_first_gain=counts["large_first_help"],
                        large_gap_first_loss=counts["large_first_hurt"],
                        p95_targets=int(np.quantile(costs,.95,method="inverted_cdf")),
                        peer_reversals=counts["peer_reversals"] if method=="A4" else "",
                        **{k:counts[k] if method=="A3" else "" for k in
                           ("on_gain","on_loss","on_same","off_gain","off_loss","off_same")}))
    emit(HERE/(stage+"-mechanisms.csv"), out)
    if overlap:
        emit(HERE/(stage+"-A4-overlap.csv"), overlap)


if __name__ == "__main__":
    bon.main_only()
    bon.check_rules(RD)
    corpus = identities()
    for stage in ("explore","validation"):
        analyze(stage,corpus)
