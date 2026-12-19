"""Reproduce the r002 A3 explore diagnostics after running the official trial."""
import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

ROLE = Path(__file__).resolve().parents[1]
BON = ROLE.parents[3]
sys.path.insert(0, str(BON))
import bon
import evaluate as ev
from panel import digest, encode, pretty, require, load_part, write_once

ART = ROLE / "artifacts"
METHOD = ev.load_method(ROLE / "submission")
VARIANTS = {"reserve8": 8, "reserve9": 9, "reserve_all": None}
QUALITY = ("ndcg10", "recall10", "hit1", "dochit10", "documents")
COST = ("targets", "windows", "tokens")


def doc(c):
    return c.rsplit("_", 1)[0]


def sources(chunks):
    return {doc(c) for c in chunks}


def policies(x, requested, local):
    # Independently recompute M, R, Cos3 and full, with and without bonus.
    raw, seeds = x["raw"], x["seeds"]
    t = raw[seeds[-1]]
    best = {d: max(raw[c] for c in seeds if doc(c) == d) for d in sources(seeds)}
    rest = [c for c in raw if c not in seeds]
    top4 = sorted(rest, key=raw.get, reverse=True)[:4]
    pools = {
        "m": set(seeds) | {c for c in rest if raw[c] >= t - 0.03},
        "r": set(seeds) | set(top4),
        "cos3": set(seeds) | ev.subset(x, 3),
        "full": set(raw),
    }
    require(set(requested) == pools["m"], "Wrong M")
    for pool, members in pools.items():
        used = [c for c in raw if c in members]
        f = {c: 2 * raw[c] + local[c] for c in used}
        fb = {c: f[c] + 3 * max(best[doc(c)] - t, 0) for c in used}
        plain = sorted(used, key=f.get, reverse=True)
        rewarded = sorted(used, key=fb.get, reverse=True)
        yield pool, plain[:10], used
        yield pool + "_bonus", rewarded[:10], used
        if pool == "m":
            for name, k in VARIANTS.items():
                yield name, METHOD._reserve(plain, rewarded, k), used
    for name in ("independent", "rrf3"):
        ranked, used = ev.reference(name, x, local)
        yield name, ranked, used


def record(row, ranked, used):
    require(len(ranked) == len(set(ranked)) == 10, "Invalid ranking")
    m = ev.measure(row, ranked, used)
    docs = sources(ranked)
    return dict(qid=row["qid"], ranking=ranked, requested=list(used),
                dochit10=int(row["source"] in docs), documents=len(docs),
                gold_rank=ranked.index(row["gold"]) + 1 if row["gold"] in ranked else None,
                **m)


def summarize(rows):
    summary = {key: sum(r[key] for r in rows) / len(rows) for key in (*QUALITY, *COST, "active")}
    summary["p95"] = {k: float(ev.np.quantile([r[k] for r in rows], 0.95)) for k in COST}
    return summary


def compare(rows, baseline, keep):
    pairs = [(a, b) for a, b, use in zip(rows, baseline, keep, strict=True) if use]
    if not pairs:
        return {"n": 0}
    result = {"n": len(pairs),
              "changed": sum(a["ranking"] != b["ranking"] for a, b in pairs),
              "first_changed": sum(a["ranking"][0] != b["ranking"][0] for a, b in pairs)}
    for key in QUALITY:
        diffs = [a[key] - b[key] for a, b in pairs]
        result[key] = {"delta": sum(diffs) / len(diffs), "up": sum(d > 0 for d in diffs),
                       "down": sum(d < 0 for d in diffs)}
    return result


def examples(candidate, baseline):
    cases = {}
    for a, b in zip(candidate, baseline, strict=True):
        if a["recall10"] != b["recall10"]:
            key = "rescued" if a["recall10"] else "lost"
        elif a["dochit10"] > b["dochit10"]:
            key = "doc_only"
        elif a["ndcg10"] > b["ndcg10"]:
            key = "raised"
        else:
            continue
        cases.setdefault(key, dict(qid=a["qid"], old_rank=b["gold_rank"], new_rank=a["gold_rank"],
                                   old_docs=b["documents"], new_docs=a["documents"]))
    return cases


def run(trial):
    bon.check_rules(ROLE.parents[1])
    official = ART / trial
    report = json.loads((official / "metrics.json").read_bytes())
    require(report["stage"] == "explore" and report["submission"] == bon.fingerprint(ROLE / "submission"),
            "Wrong official result")
    panel = load_part("explore")
    payload = gzip.decompress((official / "per_query.jsonl.gz").read_bytes())
    require(digest(payload) == report["per_query_sha256"], "Wrong per-query digest")
    stats = defaultdict(list)
    seed_counts = []
    for row, line in zip(panel, payload.splitlines(), strict=True):
        x = row["x"]
        ranked, used = ev.predict(METHOD, row)
        entry = json.loads(line)
        require(entry["qid"] == row["qid"] and entry["source"] == row["source"]
                and entry["ranking"] == ranked and entry["requested"] == list(used), "Trial mismatch")
        require(doc(row["gold"]) == row["source"] and set(ranked) <= set(used), "Wrong identity")
        seed_counts.append(len(sources(x["seeds"])))
        stats["final"].append(record(row, ranked, used))
        for name, order, request in policies(x, used, row["local"]):
            stats[name].append(record(row, order, request))
        a, b = stats["m"][-1]["ranking"], stats["m_bonus"][-1]["ranking"]
        require(sources(ranked) == (sources(a) | sources(b)), "Lost or unexpected source")
        require(ranked[0] == b[0], "Changed first place")
    summaries = {name: summarize(rows) for name, rows in stats.items()}
    for name, reference in {"final": "candidate", "cos3": "cos3", "full": "cos10",
                            "independent": "independent", "rrf3": "rrf3"}.items():
        require(all(summaries[name][k] == report["metrics"][reference][k]
                    for k in (*QUALITY[:3], *COST, "active")), "Metric mismatch")
    everyone = [True] * len(panel)
    changed = [a["ranking"] != b["ranking"] for a, b in zip(stats["final"], stats["m_bonus"], strict=True)]
    groups = {"all": everyone, "changed": changed, **{
        f"docs_{lo}_{hi}": [lo <= n <= hi for n in seed_counts] for lo, hi in ((1, 5), (6, 8), (9, 10))
    }}
    analysis = {
        "summaries": summaries,
        "paired_final": {
            name: {group: compare(stats["final"], stats[name], flag) for group, flag in groups.items()}
            for name in ("independent", "m", "m_bonus", "full_bonus")
        },
        "examples_vs_m_bonus": examples(stats["final"], stats["m_bonus"]),
        "vs_m_bonus": {name: compare(stats[name], stats["m_bonus"], everyone)
                       for name in VARIANTS},
    }
    print(json.dumps(summaries))
    print(json.dumps(analysis["examples_vs_m_bonus"]))
    for name in ("m", "m_bonus", "independent", "full_bonus"):
        print(name, json.dumps(analysis["paired_final"][name]["all"]))
    for group, m in analysis["paired_final"]["m_bonus"].items():
        print(group, json.dumps(m))
    # Use a separate diagnostics directory when replaying with another official trial.
    root = ART if trial == "final" else ART / ("replay_" + trial)
    ledger = []
    for name, rows in stats.items():
        if name == "final":
            kind = "primary"
            file = official / "metrics.json"
        else:
            kind = "variant" if name in VARIANTS else "control"
            file = root / name / "metrics.json"
            data = b"".join(encode(r) for r in rows)
            write_once(file.parent / "per_query.jsonl.gz", gzip.compress(data, mtime=0))
            write_once(file, pretty(dict(stage="explore", n=len(panel), metrics=summaries[name],
                                         per_query_sha256=digest(data))))
        ledger.append(dict(name=name, kind=kind, evidence=file.relative_to(ROLE).as_posix(),
                           **{k: summaries[name][k] for k in (*QUALITY[:3], "tokens")}))
    write_once(root / "diagnostics" / "summary.json", pretty(analysis))
    write_once(root / "ledger.json", pretty(ledger))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("trial", choices=("final", "a3-recheck"), default="final", nargs="?")
    run(cli.parse_args().trial)
