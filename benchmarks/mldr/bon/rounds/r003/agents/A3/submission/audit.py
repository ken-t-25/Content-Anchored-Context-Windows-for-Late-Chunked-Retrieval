"""Reconcile the selected preset with official final and summarize post-hoc contrasts."""
import gzip
import json
from collections import defaultdict

from sweep import CONTROLS, NAMES, OUT, ROLE, diagnostics, doc, settings
from bon import candidate_id
from evaluate import interval
from panel import digest, load_part, pretty, require, write_once

SELECTED = "separate"
FIELDS = ("ndcg10", "recall10", "hit1", "tokens")


def read(name):
    folder = OUT / name
    report = json.loads((folder / "metrics.json").read_bytes())
    body = gzip.decompress((folder / "per_query.jsonl.gz").read_bytes())
    require(digest(body) == report["per_query_sha256"], name)
    return report, [json.loads(line) for line in body.splitlines()]


def entry(name, kind, metrics):
    return dict(name=name, kind=kind, evidence=f"artifacts/{name}/metrics.json",
                **{k: metrics[k] for k in FIELDS})


def compare(indices, stats):
    result = {}
    for name, records in stats.items():
        group = [records[i] for i in indices]
        item = dict(ndcg10=sum(a["ndcg10"] for a in group)/len(group),
                    documents=sum(a["documents"] for a in group)/len(group))
        for key in ("ndcg10", "recall10", "hit1", "dochit"):
            diff = [stats["final"][i][key]-records[i][key] for i in indices]
            if key != "ndcg10":
                item[key] = int(sum(a[key] for a in group))
            item[key+"_plus_minus"] = [sum(d > 0 for d in diff), sum(d < 0 for d in diff)]
        result[name] = item
    return dict(n=len(indices), by_rule=result)


def main():
    rows = load_part("explore")
    report, final = read("final")
    require(report["submission"] == candidate_id(ROLE.parents[1], ROLE.name), "submission mismatch")
    selected = report["metrics"]["candidate"]
    ledger = [dict(entry("final", "primary", selected), preset=SELECTED,
                   replay_of=f"artifacts/{SELECTED}/metrics.json")]
    stats = {"final": [], "independent": []}
    groups = defaultdict(list)
    examples = {}
    for i, (row, trial) in enumerate(zip(rows, final, strict=True)):
        x, source = row["x"], row["source"]
        request, bonus = settings(x)
        require((row["qid"], source, request) ==
                (trial["qid"], trial["source"], trial["requested"]), "request mismatch")
        for name, ranking in [("final",trial["ranking"]), ("independent",x["seeds"])]:
            stats[name].append(diagnostics(row, ranking, request if name == "final" else []))
        m = len(bonus["full"])
        bucket = "1-4" if m <= 4 else "5-7" if m <= 7 else "8-10"
        for key in ("all", bucket, "top_match" if doc(x["seeds"][0]) == source else "top_miss",
                    "disjoint" if bonus[SELECTED] != bonus["half"] else "same_half"):
            groups[key].append(i)
    for name in NAMES:
        metrics, detail = read(name)
        score = metrics["metrics"]["candidate"]
        require(all(score[k] == selected[k] for k in ("targets","windows","tokens")), "budget mismatch")
        for r, t in zip(detail, final, strict=True):
            require(all(r[k] == t[k] for k in ("qid","source","requested")), name)
            if name == SELECTED:
                require(r["ranking"] == t["ranking"], "official ranking changed")
        if name == SELECTED:
            require(all(score[k] == v for k, v in selected.items()), "official score changed")
        else:
            ledger.append(entry(name, "control" if name in CONTROLS else "variant", score))
        if name in (*CONTROLS, "repeat", "adjacent"):
            stats[name] = [r["candidate"] for r in detail]
        if name == "full":
            for bucket in ("1-4", "8-10"):
                def delta(i):
                    return stats["final"][i]["ndcg10"] - stats["full"][i]["ndcg10"]

                for label, extreme in [("gain",max), ("loss",min)]:
                    i = extreme(groups[bucket], key=delta)
                    row = rows[i]
                    x = row["x"]
                    _, bonus = settings(x)
                    source = row["source"]
                    ranks = [t["ranking"] for t in (detail[i], final[i])]
                    positions = [r.index(row["gold"])+1 if row["gold"] in r else None for r in ranks]
                    examples[bucket+"_"+label] = dict(
                        line=i+1, delta=delta(i), m=len(bonus["full"]), gold_rank=positions,
                        gold_seeds=sum(doc(c) == source for c in x["seeds"]),
                        gold_bonus=[bonus[n][source] for n in ("full",SELECTED)],
                        first_doc_correct=[doc(r[0]) == source for r in ranks])
    sources = [r["source"] for r in rows]
    ci = {name: interval([a["ndcg10"]-b["ndcg10"] for a, b in
                          zip(stats["final"], stats[name], strict=True)], sources)
          for name in CONTROLS}
    summary = dict(groups={key:compare(indices, stats) for key, indices in groups.items()},
                   paired_ndcg10_ci95=ci, bootstrap=dict(seed=0, reps=10000, unit="source"),
                   examples_vs_full=examples)
    write_once(OUT/"diagnostics"/"summary.json", pretty(summary))
    write_once(OUT/"ledger.json", pretty(ledger))
    for key, group in summary["groups"].items():
        print(key, group["n"])
        for name, r in group["by_rule"].items():
            print(name, round(r["ndcg10"], 6), round(r["documents"], 3),
                  r["recall10"], r["hit1"], r["dochit"],
                  *(r[k+"_plus_minus"] for k in ("ndcg10","recall10","hit1","dochit")))
    print(ci, examples)


if __name__ == "__main__":
    main()
