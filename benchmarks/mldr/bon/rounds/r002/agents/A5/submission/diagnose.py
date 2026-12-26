"""Check the official replay and summarize the fixed primary versus matched controls."""
from pathlib import Path
import gzip
import json
import math
import sys

from screen import SEAT, TRIALS, evaluate, metrics, panel, pools, p95, summary

ROOT = SEAT / "artifacts"
PRIMARY = "gap25"


def read_detail(trial):
    with gzip.open(ROOT / trial / "per_query.jsonl.gz", "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def read_json(trial):
    return json.loads((ROOT / trial / "metrics.json").read_bytes())


def replay_control(row, on):
    x = row["x"]
    raw = x["raw"]
    pool = pools(x)["m"]
    used = pool if on else []
    local = {k: row["local"][k] for k in used}
    order = sorted(pool, key=lambda k: 2*raw[k] + local[k] if on else 3*raw[k], reverse=True)
    return metrics(row, order[:10], used)


def random_expectation(scores, prob):
    # Expected mean over random subsets with exactly the same active count.
    keys = scores[0]["m_bonus"]
    expected = {key: sum(prob*s["m_bonus"][key] + (1-prob)*s["m_off"][key]
                         for s in scores)/len(scores) for key in keys}
    # Marginal quantile over (uniform query, random gate), not an expected sample p95.
    for key in ("tokens", "windows", "targets"):
        expected["mixture_p95_" + key] = sorted(s["m_bonus"][key] for s in scores)[
            math.ceil((1 - .05/prob)*len(scores))-1]
    return expected


def ledger_entry(name, kind, record, trial):
    return dict(name=name, kind=kind, evidence="artifacts/" + trial + "/metrics.json",
                **{k: record[k] for k in ("ndcg10", "recall10", "hit1", "tokens")})


def main():
    rows = panel.load_part("explore")
    final = read_json("final")
    screen = read_json("screen")
    candidate = final["metrics"]["candidate"]
    assert all(screen[PRIMARY][k] == v for k, v in candidate.items())
    data = []
    detail = []
    for row, off, previous in zip(rows, read_detail("final"), read_detail("screen"), strict=True):
        assert off["qid"] == previous["qid"] == row["qid"]
        scores = previous["results"]
        x = row["x"]
        on = x["raw"][x["seeds"][0]] - x["raw"][x["seeds"][1]] <= .025
        assert off["requested"] == (pools(x)["m"] if on else [])
        assert metrics(row, off["ranking"], off["requested"]) == scores[PRIMARY]
        ctrl = replay_control(row, on)
        assert all(ctrl[k] == scores[PRIMARY][k] for k in ("windows", "targets", "tokens"))
        if not on:
            assert all(ctrl[k] == 0 for k in ("targets", "windows", "tokens"))
        record = {k:scores[k] for k in ("independent", "m_off", "m_bonus", PRIMARY)}
        record["no_bonus"] = ctrl
        raw_extras = len(x["raw"]) - 10
        record["raw_extras"] = raw_extras
        detail.append(dict(qid=row["qid"], gate=on, raw_extras=raw_extras, no_bonus=ctrl))
        data.append(record)
    result = {}
    for group, active in (("on", 1), ("off", 0), ("all", None)):
        selected = [item for item in data if active is None or item[PRIMARY]["active"] == active]
        counts = [item["raw_extras"] for item in selected]
        selected = [{k:v for k,v in item.items() if k != "raw_extras"} for item in selected]
        result[group] = dict(n=len(selected), mean_raw_extra=sum(counts)/len(counts),
                             p95_raw_extra=p95(counts), max_tokens=max(s[PRIMARY]["tokens"] for s in selected),
                             vs_independent=summary(selected), vs_m_bonus=summary(selected, "m_bonus"),
                             vs_m_off=summary(selected, "m_off"), vs_no_bonus=summary(selected, "no_bonus"))
    result["random_expected"] = random_expectation(data, candidate["active"])
    result["no_bonus"] = result["all"]["vs_independent"]["no_bonus"]
    target = ROOT / "diagnosis"
    target.mkdir(exist_ok=False)
    panel.write_once(target / "metrics.json", panel.pretty(result))
    with gzip.open(target / "per_query.jsonl.gz", "xb") as z:
        for record in detail:
            z.write(panel.encode(record))
    ledger = [ledger_entry(PRIMARY, "primary", candidate, "final")]
    for name, record in screen.items():
        if name != PRIMARY:
            ledger.append(ledger_entry(name, "variant" if name in TRIALS else "control", record, "screen"))
    for name in ("no_bonus", "random_expected"):
        ledger.append(ledger_entry(name, "control", result[name], "diagnosis"))
    assert len({e["name"] for e in ledger}) == len(ledger)
    assert len([e for e in ledger if e["kind"] != "control"]) == 8
    panel.write_once(ROOT / "ledger.json", panel.pretty(ledger))
    for group in ("on", "off", "all"):
        r = result[group]
        print(group, r["n"], r["mean_raw_extra"], r["p95_raw_extra"], r["max_tokens"])
        for name in ("independent", "m_bonus", "m_off", PRIMARY, "no_bonus"):
            print(name, r["vs_independent"][name])
        for base in ("vs_m_bonus", "vs_m_off", "vs_no_bonus"):
            print(base, {k:v for k,v in r[base][PRIMARY].items() if k.endswith(
                ("wins", "losses", "lost", "rescued"))})
    print("random_expected", result["random_expected"])
    for sign in (-1, 1):
        for group in (0, 1):
            # Report first examples in panel order, by row number only.
            matches = [i for i, d in enumerate(data)
                       if d[PRIMARY]["active"] == group and
                       (d[PRIMARY]["recall10"] - d["independent"]["recall10"]) * sign > 0]
            if matches:
                i = matches[0]
                print("example", sign, group, i+1, {k:(v["ndcg10"], v["dochit10"])
                    for k,v in data[i].items() if k != "raw_extras"})


if __name__ == "__main__":
    main()
