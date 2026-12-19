"""CPU exploratory sweep. Write only to a fresh local A1 artifact directory."""
import argparse
import gzip
import json
from pathlib import Path
import re
import sys

ROLE = Path(__file__).resolve().parents[1]
ROUND = ROLE.parents[1]
sys.path.insert(0, str(ROUND.parents[1]))
from bon import check_rules
from evaluate import (encode, digest, load_part, measure, pretty, reference,
                      summarize, write_once)


def order(x, local, w, guard):
    raw = x["raw"]
    second = raw[x["seeds"][1]]
    return sorted(raw, key=lambda k: w * raw[k] + local[k]
                  + guard * max(0., raw[k] - second), reverse=True)[:10]


def compare(rows, metrics, base):
    pairs = list(zip(metrics, base, strict=True))
    delta = [m["ndcg10"] - b["ndcg10"] for m, b in pairs]
    return dict(n=len(pairs), delta=sum(delta)/len(pairs) if pairs else None,
                wins=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta),
                top_gain=sum(m["hit1"] > b["hit1"] for m, b in pairs),
                top_loss=sum(m["hit1"] < b["hit1"] for m, b in pairs),
                in10=sum(m["recall10"] > b["recall10"] for m, b in pairs),
                out10=sum(m["recall10"] < b["recall10"] for m, b in pairs))


def gap(row):
    x = row["x"]
    a, b = x["seeds"][:2]
    return x["raw"][a] - x["raw"][b]


def main(tag):
    check_rules(ROUND)
    assert re.fullmatch(r"[a-z0-9_-]{1,32}", tag)
    root = ROLE / "artifacts" / tag
    root.mkdir(parents=True, exist_ok=False)
    rows = load_part("explore")
    seeds = [measure(r, r["x"]["seeds"], []) for r in rows]
    control = [measure(r, *reference("cos10", r["x"], r["local"])) for r in rows]
    out = {}
    groups = {"gap_lt_01": [], "gap_ge_01": []}
    for i, row in enumerate(rows):
        groups["gap_ge_01" if gap(row) >= .01 else "gap_lt_01"].append(i)
    for w in (1, 1.5, 2, 3):
        for guard in (0, 1, 3):
            name = f"w{w}-g{guard}"
            stats, records, cases = [], [], {}
            for i, row in enumerate(rows):
                x = row["x"]
                used = list(x["raw"])
                local = {c: row["local"][c] for c in used}
                ranked = order(x, local, w, guard)
                m = measure(row, ranked, used)
                stats.append(m)
                records.append(encode(dict(qid=row["qid"], ranking=ranked, metrics=m)))
                diff = m["hit1"] - control[i]["hit1"]
                if diff and str(diff) not in cases:
                    cos = reference("cos10", x, local)[0]
                    cases[str(diff)] = dict(line=i+1, gap=gap(row),
                        raw_top_is_correct=bool(seeds[i]["hit1"]),
                        cos_pair=[x["raw"][cos[0]], local[cos[0]]],
                        new_pair=[x["raw"][ranked[0]], local[ranked[0]]])
            if (w, guard) == (2, 0):
                assert stats == control
            buf = b"".join(records)
            write_once(root / (name + ".jsonl.gz"), gzip.compress(buf, mtime=0))
            out[name] = dict(w=w, guard=guard, metrics=summarize(stats, seeds),
                vs_cos10=compare(rows, stats, control), vs_raw=compare(rows, stats, seeds),
                cases=cases, sha256=digest(buf), by_gap={})
            for g, indices in groups.items():
                a, b, c = ([series[j] for j in indices] for series in (stats, seeds, control))
                out[name]["by_gap"][g] = dict(vs_raw=compare(rows,a,b), vs_cos10=compare(rows,a,c))
            write_once(root / (name + ".json"), pretty(out[name]))
            print(name, *(round(out[name]["metrics"][k], 6) for k in ("ndcg10", "recall10", "hit1")),
                  out[name]["vs_raw"]["top_gain"], out[name]["vs_raw"]["top_loss"],
                  out[name]["by_gap"]["gap_ge_01"]["vs_raw"]["top_loss"], flush=True)
    write_once(root / "summary.json", pretty(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    main(parser.parse_args().tag)
