"""Offline exploration of constrained M+B gates. Only this script reads labels."""
from pathlib import Path
import gzip
import json
import math
import sys

SEAT = Path(__file__).resolve().parents[1]
BON = SEAT.parents[3]
sys.path.insert(0, str(BON))
import evaluate
import panel


def doc(c):
    return c.rsplit("_", 1)[0]


def pools(x):
    raw, seeds = x["raw"], x["seeds"]
    t = raw[seeds[-1]]
    extra = sorted((k for k in raw if k not in seeds), key=raw.get, reverse=True)
    groups = {
        "m": {k for k in raw if raw[k] >= t - .03} | set(seeds),
        "r": set(extra[:4]) | set(seeds),
        "cos3": evaluate.subset(x, 3) | set(seeds),
        "cos10": set(raw),
        "seed": set(seeds),
    }
    return {name: [k for k in raw if k in group] for name, group in groups.items()}


def bonuses(x):
    raw, seeds = x["raw"], x["seeds"]
    best = {}
    for k in seeds:
        d = doc(k)
        best[d] = max(raw[k], best.get(d, raw[k]))
    return {k: 3 * max(0., best[doc(k)] - raw[seeds[-1]]) for k in raw}


def signals(x, b):
    raw, s = x["raw"], x["seeds"]
    scores = sorted((3*raw[k] + b[k] for k in s), reverse=True)
    return (raw[s[0]] - raw[s[1]], (scores[0] - scores[1]) / 3,
            raw[s[0]] - raw[s[-1]])


# Family, threshold in raw units, off path. Chosen from unlabeled score quantiles.
TRIALS = {
    "gap25": (0, .025, "m_off"),
    "gap25_keep": (0, .025, "independent"),
    "gap25_seed": (0, .025, "seed_off"),
    "margin35": (1, .035, "m_off"),
    "margin35_keep": (1, .035, "independent"),
    "margin35_seed": (1, .035, "seed_off"),
    "spread65": (2, .065, "m_off"),
    "spread65_keep": (2, .065, "independent"),
}


def metrics(row, ranked, requested):
    stats = evaluate.measure(row, ranked, requested)
    docs = {doc(k) for k in ranked}
    assert len(ranked) == len(set(ranked)) == 10
    return dict(stats, dochit10=int(row["source"] in docs), documents=len(docs))


def replay(row):
    x = row["x"]
    groups, b = pools(x), bonuses(x)
    raw, seeds = x["raw"], x["seeds"]
    gaps = signals(x, b)
    settings = {name: ("m_bonus" if gaps[i] <= threshold else off)
                for name, (i, threshold, off) in TRIALS.items()}
    scored = {}
    for name in evaluate.REFERENCE:
        order, used = evaluate.reference(name, x, row["local"])
        scored[name] = metrics(row, order, used)
    for key, group in groups.items():
        for bonus in (True, False):
            if key == "seed" or (not bonus and key in ("cos3", "cos10")):
                continue
            local = {k: row["local"][k] for k in group}
            order = sorted(group, key=lambda k: 2*raw[k] + local[k] + (b[k] if bonus else 0),
                           reverse=True)[:10]
            scored[key + ("_bonus" if bonus else "")] = metrics(row, order, group)
        if key in ("m", "seed"):
            order = sorted(group, key=lambda k: 3*raw[k] + b[k], reverse=True)[:10]
            scored[key + "_off"] = metrics(row, order, [])
    scored.update({name: scored[choice] for name, choice in settings.items()})
    return scored


def p95(seq):
    return sorted(seq)[math.ceil(.95*len(seq))-1]


def summary(all_stats, baseline="independent"):
    result = {}
    for name in all_stats[0]:
        values = [s[name] for s in all_stats]
        base = [s[baseline] for s in all_stats]
        means = evaluate.summarize(values, base)
        for key in ("tokens", "windows", "targets"):
            means["p95_" + key] = p95([v[key] for v in values])
        for key in ("ndcg10", "hit1", "dochit10"):
            means[key+"_wins"] = sum(v[key] > b[key] for v, b in zip(values, base))
            means[key+"_losses"] = sum(v[key] < b[key] for v, b in zip(values, base))
        result[name] = means
    return result


def save(where, rows, scores, report):
    where.mkdir(parents=True, exist_ok=False)
    panel.write_once(where / "metrics.json", panel.pretty(report))
    with gzip.open(where / "per_query.jsonl.gz", "xb") as z:
        for row, stat in zip(rows, scores, strict=True):
            z.write(panel.encode(dict(qid=row["qid"], results=stat)))


def main():
    rows = panel.load_part("explore")
    assert len(rows) == len({r["source"] for r in rows}) == 4396
    assert all(doc(r["gold"]) == r["source"] for r in rows)
    scores = [replay(row) for row in rows]
    report = summary(scores)
    save(SEAT/"artifacts"/"screen", rows, scores, report)
    for name, values in report.items():
        print(name, *(round(values[k], 6) for k in (
            "ndcg10", "recall10", "hit1", "dochit10", "documents", "tokens", "active")))


if __name__ == "__main__":
    main()
