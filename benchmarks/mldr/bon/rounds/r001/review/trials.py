"""Reconcile all submitted exploration grids including controls and failed directions."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RD = HERE.parent
import csv
import io


def get(path):
    return json.loads(path.read_bytes())


def main():
    records = []
    for a in ("A1", "A2", "A3", "A4", "A5", "A6"):
        path = RD/"agents"/a/"artifacts"
        final = get(path/"final/metrics.json")["metrics"]["candidate"]
        phase = "explore"
        if a=="A1":
            grid = {k:v["metrics"] for k,v in get(path/"sweep01/summary.json").items()}
            variants, pick = set(grid)-{"w2-g0"}, "w1.5-g1"
        elif a=="A2":
            cv = get(path/"cv01/metrics.json")
            grid = cv["metrics"]
            variants, pick = set(cv["settings"])-{"constant"}, "linear"
            if cv["primary"]!=pick:
                raise ValueError("A2 primary mismatch")
        elif a=="A3":
            grid = get(path/"gates01/metrics.json")
            variants = {k for k in grid if not k.startswith("gap_") and k not in ("never","always")}
            pick = "any20"
        elif a=="A4":
            grid = {p.name:get(p/"metrics.json")["metrics_vs_cos10"] for p in sorted(path.glob("scan-*"))}
            variants,pick = set(grid)-{"scan-control"}, "scan-v02"
        elif a=="A5":
            trial = get(path/"grid01/metrics.json")
            grid, variants, pick = trial["metrics"], set(trial["grid"]), "mid"
            if trial["primary"]!=pick:
                raise ValueError("A5 primary mismatch")
        else:
            grid = get(path/"sweep01/metrics.json")["metrics"]
            variants, pick = {k for k in grid if k.startswith("length_")}, "length_10"
        if not (pick in variants and len(variants)<=12):
            raise ValueError("Wrong trial count")
        for name, m in grid.items():
            used = (name == ("full" if a=="A2" else pick))
            if used and any(abs(m[k]-final[k])>1e-12 for k in ("ndcg10","hit1","recall10","tokens","windows")):
                raise ValueError("Incorrect replay for "+a)
            if a=="A2":
                phase = "fit" if name=="full" else "out-of-fold" if name in cv["settings"] else "explore"
            if a=="A6" and name=="oof":
                phase = "out-of-fold"
            records.append(dict(seat=a, setting=name,
                  type="primary" if name==pick else "variant" if name in variants else "refit" if used else "control",
                  measure=phase, official_match=int(used),
                  **{k:m[k] for k in ("ndcg10","recall10","hit1","targets","windows","tokens","active")}))
        print(a,len(variants),"settings,",len(grid),"total rows")
    if sum(r["type"] in ("primary","variant") for r in records)!=50 or sum(r["official_match"] for r in records)!=6:
        raise ValueError("Missing trial")
    stream = io.StringIO()
    w = csv.DictWriter(stream,list(records[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    dest = HERE/"explore-trials.csv"
    raw = stream.getvalue().encode()
    if dest.exists():
        if dest.read_bytes()!=raw:
            raise ValueError("Different trials")
    else:
        with dest.open("xb") as f:
            f.write(raw)


if __name__=="__main__":
    main()
