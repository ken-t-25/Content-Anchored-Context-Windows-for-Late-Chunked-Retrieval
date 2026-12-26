"""Replay A2 alternatives on explore only. Run with -B from the project root."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

import method

ROLE = Path(__file__).resolve().parents[1]
BON = ROLE.parents[3]
sys.path.insert(0, str(BON))
import bon
from evaluate import measure, reference, summarize
from panel import digest, encode, load_part, pretty, require, write_once

# Hypothesis: cap the top source relative to the next distinct source.
# Compare the M width, half and double the width against fixed clipping
# and proportional shrinkage. Controls are defined in ROUND.md.
SETTINGS = {
    "lead030": ("lead", .030),
    "lead015": ("lead", .015),
    "lead060": ("lead", .060),
    "cap030": ("cap", .030),
    "cap060": ("cap", .060),
    "half": ("scale", .5),
}
CONTROLS = ("independent", "rrf3", "M", "M+B", "R", "R+B",
            "cos3", "cos3+B", "cos10", "cos10+B")
PRIMARY = "lead030"
COSTS = ("tokens", "windows", "targets")
GROUPS = ("all", "wide", "narrow", "detached", "clipped", "excluded")


def pools(x):
    raw, seeds = x["raw"], x["seeds"]
    anchor = set(seeds)
    extras = [c for c in raw if c not in anchor]
    margin = anchor | {c for c in extras if raw[c] >= raw[seeds[9]] - .03}
    fixed = anchor | set(sorted(extras, key=raw.get, reverse=True)[:4])
    cos3 = anchor.union(*(x["near"][c] for c in seeds[:3]))
    return {"M": [c for c in raw if c in margin],
            "R": [c for c in raw if c in fixed],
            "cos3": [c for c in raw if c in cos3], "cos10": list(raw)}


def source(c):
    return c.rsplit("_", 1)[0]


def compare(current, base):
    pairs = list(zip(current, base, strict=True))
    def count(key, sign):
        return sum((a[key] - b[key]) * sign > 0 for a, b in pairs)
    return dict(n=len(pairs), improved=count("ndcg10", 1), worse=count("ndcg10", -1),
                rescued=count("recall10", 1), lost=count("recall10", -1),
                doc_in=count("doc_hit", 1), doc_out=count("doc_hit", -1),
                first_in=count("hit1", 1), first_out=count("hit1", -1),
                docs_up=count("docs", 1), docs_down=count("docs", -1),
                delta={k: sum(a[k] - b[k] for a, b in pairs)/len(pairs)
                       for k in ("ndcg10", "recall10", "hit1", "doc_hit", "docs")})


def replay(row):
    x = row["x"]
    raw, seeds = x["raw"], x["seeds"]
    require(source(row["gold"]) == row["source"], "Gold alignment failed")
    require(all(source(c) == source(s) for s, near in x["near"].items() for c in near),
            "Neighbor crosses document boundary")
    choices = pools(x)
    require(choices["M"] == method.plan(x), "Changed M")
    # Compute the control bonuses independently of the submission.
    t = raw[seeds[9]]
    gaps = {d: max(0., max(raw[c] for c in seeds if source(c) == d) - t)
            for d in {source(c) for c in seeds}}
    first, second = (sorted(gaps.values(), reverse=True) + [0.])[:2]
    results, traces = {}, {}
    for name in (*CONTROLS, *SETTINGS):
        if name in ("independent", "rrf3"):
            ranked, used = reference(name, x, row["local"])
        else:
            used = choices["M" if name in SETTINGS else name.split("+")[0]]
            local = {c: row["local"][c] for c in used}
            mode, factor = SETTINGS.get(name, ("scale", float(name.endswith("+B"))))
            limit = second + factor if mode == "lead" else factor
            bonus = {d: 3 * (g * factor if mode == "scale" else min(g, limit))
                     for d, g in gaps.items()}
            ranked = sorted(used, key=lambda c: 2*raw[c]+local[c]+bonus[source(c)],
                            reverse=True)[:10]
            if name == PRIMARY:
                require(ranked == method.rank(x, local), "Implementation differs from hypothesis")
        require(len(ranked) == len(set(ranked)) == 10 and set(ranked) <= raw.keys(),
                "Invalid top ten")
        docs = {source(c) for c in ranked}
        results[name] = dict(**measure(row, ranked, used), docs=len(docs),
                             doc_hit=int(row["source"] in docs))
        traces[name] = dict(ranked=ranked, requested=used, metrics=results[name])
    group = ["all", "wide" if first >= .06 else "narrow"]
    if first - second >= .06:
        group.append("detached")
    if first > second + .03 and len(gaps) > 1:
        group.append("clipped")
    if row["gold"] in raw and row["gold"] not in choices["M"]:
        group.append("excluded")
    detail = dict(qid=row["qid"], source=row["source"], spread=first, lead=first-second,
                  groups=group, methods=traces)
    return results, detail


def explore(folder):
    require(not folder.exists(), "Choose a fresh run name")
    rows = load_part("explore")
    stats = {name: [] for name in (*CONTROLS, *SETTINGS)}
    subgroups = {name: [] for name in GROUPS}
    payload = bytearray()
    for i, row in enumerate(rows):
        results, detail = replay(row)
        payload.extend(encode(detail))
        for name, value in results.items():
            stats[name].append(value)
        for group in detail["groups"]:
            subgroups[group].append(i)
    means = {key: dict(**summarize(ms, stats["independent"]),
                       p95={k: float(np.quantile([m[k] for m in ms], .95)) for k in COSTS})
             for key, ms in stats.items()}
    paired = {}
    for name, ix in subgroups.items():
        if ix:
            paired[name] = {}
            for k in ("M", "M+B", "cos10+B", *SETTINGS):
                paired[name][k] = {ref: compare([stats[k][i] for i in ix],
                                                [stats[ref][i] for i in ix])
                                   for ref in ("M", "M+B", "cos10+B") if ref != k}
    report = dict(stage="explore", n=len(rows), settings=SETTINGS, primary=PRIMARY,
                  submission=bon.fingerprint(ROLE / "submission"),
                  per_query_sha256=digest(payload), metrics=means, paired=paired)
    write_once(folder / "per_query.jsonl.gz", gzip.compress(bytes(payload), compresslevel=4, mtime=0))
    write_once(folder / "metrics.json", pretty(report))
    for k, m in means.items():
        print(k, *[round(m[f], 7) for f in ("ndcg10", "recall10", "hit1", "doc_hit",
                                              "docs", "rescued", "lost", "tokens")])
    for group in paired:
        print(group, json.dumps(paired[group][PRIMARY], ensure_ascii=False))


def ledger(folder):
    folder_final = ROLE / "artifacts" / "final"
    study = json.loads((folder / "metrics.json").read_bytes())
    final = json.loads((folder_final / "metrics.json").read_bytes())
    require(study["submission"] == final["submission"] == bon.fingerprint(ROLE / "submission"),
            "Code changed")
    require(study["n"] == final["n_queries"] == final["n_sources"] == 4396, "Panel mismatch")
    for folder_path, record in ((folder, study), (folder_final, final)):
        require(digest(gzip.decompress((folder_path / "per_query.jsonl.gz").read_bytes()))
                == record["per_query_sha256"], "Replay files changed")
    with gzip.open(folder / "per_query.jsonl.gz") as f, gzip.open(folder_final / "per_query.jsonl.gz") as g:
        for left, right in zip(f, g, strict=True):
            a, b = json.loads(left), json.loads(right)
            variant = a["methods"][PRIMARY]
            require((a["qid"], a["source"], variant["ranked"], variant["requested"])
                    == (b["qid"], b["source"], b["ranking"], b["requested"]), "Ranking mismatch")
    for key, summary in final["metrics"].items():
        m = study["metrics"][PRIMARY if key == "candidate" else key]
        require(all(m[f] == value for f, value in summary.items()), "Scoring mismatch")
    entries = []
    for name, m in study["metrics"].items():
        kind = "primary" if name == PRIMARY else "control" if name in CONTROLS else "variant"
        evidence = folder_final if kind == "primary" else folder
        entries.append(dict(name=name, kind=kind,
                            evidence=(evidence / "metrics.json").relative_to(ROLE).as_posix(),
                            **{k: m[k] for k in ("ndcg10", "recall10", "hit1", "tokens")}))
    write_once(ROLE / "artifacts" / "ledger.json", pretty(entries))
    print("All rows agree with final, ledger entries:", len(entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("explore", "ledger"))
    parser.add_argument("run", choices=("probe", "replay"))
    args = parser.parse_args()
    bon.check_rules(ROLE.parents[1])
    target = ROLE / "artifacts" / args.run
    (explore if args.stage == "explore" else ledger)(target)
