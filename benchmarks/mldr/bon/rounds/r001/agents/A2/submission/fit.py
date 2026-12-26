"""Reproduce all r001 A2 explore runs. Never read other data partitions."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import method

SUB = Path(__file__).resolve().parent
ROLE = SUB.parent
sys.path.insert(0, str(ROLE.parents[3]))
from bon import check_rules
from evaluate import REFERENCE, interval, measure, reference, summarize
from panel import load_part, write_once

# Primary configuration fixed before evaluation. Remaining configurations are sensitivity checks.
MAIN = "linear"
SETTINGS = {
    MAIN: (.015, .20),
    "weak": (.015, .04),
    "strong": (.015, 1.0),
    "warm": (.025, .20),
    "constant": (.015, None),
}
N_FOLDS = 5
SALT = "r001/A2/0/"


def fold(source):
    return int(sha256((SALT + str(source)).encode()).hexdigest(), 16) % N_FOLDS


def pack(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def fit(train, temp, penalty):
    """Convex regularized listwise likelihood on reachable training positives.
    Scaling uses all training inputs. Projection to [0,1] happens only at inference.
    """
    X = np.array([method.features(r["x"], r["local"]) for r in train])
    mean, scale = X.mean(0), X.std(0)
    scale[scale < 1e-10] = 1
    keep = [i for i, r in enumerate(train) if r["gold"] in r["x"]["raw"]]
    n = len(keep)
    Z = (X[keep] - mean) / scale
    if penalty is None:
        Z = Z[:, :0]
    Z = np.column_stack([np.ones(n), Z])
    width = max(len(train[i]["x"]["raw"]) for i in keep)
    raw = np.full((n, width), -np.inf)
    delta = np.zeros_like(raw)
    for j, i in enumerate(keep):
        row = train[i]
        x, local, gold = row["x"], row["local"], row["gold"]
        for k, (key, val) in enumerate(x["raw"].items()):
            raw[j, k] = (val - x["raw"][gold]) / temp
            delta[j, k] = (local[key] - local[gold]) / temp - raw[j, k]

    reg = np.full(Z.shape[1], penalty or 0.0)
    reg[0] = 0.0

    def objective(beta):
        logits = raw + (Z @ beta)[:, None] * delta
        peak = logits.max(1)
        exp = np.exp(logits - peak[:, None])
        den = exp.sum(1)
        loss = (peak + np.log(den)).mean() + .5 * reg @ (beta ** 2)
        return loss, exp / den[:, None]

    beta = np.zeros(Z.shape[1])
    beta[0] = 1 / 3
    for _ in range(40):
        loss, prob = objective(beta)
        mu = (prob * delta).sum(1)
        grad = Z.T @ mu / n + reg * beta
        if abs(grad).max() < 1e-8:
            break
        var = (prob * (delta - mu[:, None]) ** 2).sum(1)
        hess = Z.T @ (Z * var[:, None]) / n + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        for t in range(24):
            proposal = beta - step * (0.5 ** t)
            if objective(proposal)[0] <= loss + 1e-14:
                beta = proposal
                break
        else:
            raise ArithmeticError("Newton line search failed")
    else:
        raise ArithmeticError("Newton solver failed to converge")
    coef = np.zeros(len(mean)) if penalty is None else beta[1:]
    return dict(features=method.FEATURES, mean=mean.tolist(), scale=scale.tolist(),
                intercept=float(beta[0]), coef=coef.tolist(), train=len(train), reachable=n,
                temp=temp, penalty=penalty)


def evaluate_model(row, model):
    x, local = row["x"], row["local"]
    alpha = method.weight(method.features(x, local), model)
    ranking = method.blend(x, local, alpha)
    return {"alpha": alpha, "ranking": ranking, **measure(row, ranking, method.plan(x))}


def paired(a, b):
    diff = np.array([v["ndcg10"] - w["ndcg10"] for v, w in zip(a, b, strict=True)])
    return dict(delta=float(diff.mean()), wins=int(sum(diff > 0)), losses=int(sum(diff < 0)),
                rescued=sum(v["recall10"] > w["recall10"] for v, w in zip(a, b, strict=True)),
                lost=sum(v["recall10"] < w["recall10"] for v, w in zip(a, b, strict=True)))


def summarize_run(rows, predictions, baseline):
    metrics = [{k: v for k, v in p.items() if k not in {"alpha", "ranking"}} for p in predictions]
    summary = summarize(metrics, baseline["independent"])
    for field in ("targets", "windows", "tokens"):
        summary[field + "_p95"] = float(np.quantile([p[field] for p in predictions], .95))
    if "alpha" in predictions[0]:
        summary["alpha_p05_p50_p95"] = np.quantile([p["alpha"] for p in predictions], [.05,.5,.95]).tolist()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--freeze", action="store_true", help="Write weights.bin only if absent")
    args = parser.parse_args()
    if not re.fullmatch("[a-z0-9_-]{1,24}", args.tag):
        raise ValueError("Use a new short trial tag")
    check_rules(ROLE.parents[1])
    rows = load_part("explore")
    assert len(rows) == len({r["qid"] for r in rows}) == 4396
    assert len({r["source"] for r in rows}) == 4396
    assert all(set(method.plan(r["x"])) == set().union(*r["x"]["near"].values()) for r in rows)
    out = ROLE / "artifacts" / args.tag
    out.mkdir(parents=True, exist_ok=False)
    folds = [fold(r["source"]) for r in rows]
    tags = list(SETTINGS) + ["full"]
    all_runs = {name: [None] * len(rows) for name in tags}
    baseline = {name: [] for name in REFERENCE}
    for row in rows:
        for name in REFERENCE:
            ranking, used = reference(name, row["x"], row["local"])
            baseline[name].append(measure(row, ranking, used))

    audits = []
    models = {}
    for k in range(N_FOLDS):
        train = [r for i, r in enumerate(rows) if folds[i] != k]
        held = [i for i in range(len(rows)) if folds[i] == k]
        for key in ("source", "gold", "qid"):
            assert {r[key] for r in train}.isdisjoint(rows[i][key] for i in held)
        # Repeated candidates across sources are expected; no document-specific coefficients.
        seen = {c for r in train for c in r["x"]["raw"]}
        audits.append(dict(fold=k, train=len(train), held=len(held),
                           held_gold_in_training_pools=sum(rows[i]["gold"] in seen for i in held)))
        models[k] = {}
        for name, params in SETTINGS.items():
            model = fit(train, *params)
            models[k][name] = model
            for i in held:
                assert all_runs[name][i] is None
                all_runs[name][i] = evaluate_model(rows[i], model)
    full = fit(rows, *SETTINGS[MAIN])
    weights = pack(full)
    all_runs["full"] = [evaluate_model(r, full) for r in rows]
    write_once(out / "models.json", pack(models))
    write_once(out / "full.bin", weights)
    weight_path = SUB / "weights.bin"
    if args.freeze and not weight_path.exists():
        write_once(weight_path, weights)
    if weight_path.read_bytes() != weights:
        raise RuntimeError("Refit differs from the frozen weights")

    payload = b"".join(pack(dict(qid=r["qid"], source=r["source"], fold=folds[i],
                                 **{n: run[i] for n, run in {**baseline, **all_runs}.items()}))
                       for i, r in enumerate(rows))
    write_once(out / "per_query.jsonl.gz", gzip.compress(payload, mtime=0))
    metrics = {n: summarize_run(rows, p, baseline) for n, p in {**baseline, **all_runs}.items()}
    main_run = all_runs[MAIN]
    pairs = {}
    for n, p in {**baseline, "constant": all_runs["constant"]}.items():
        pairs[n] = paired(main_run, p)
        if n in {"constant", "cos10"}:
            diff = [v["ndcg10"] - w["ndcg10"] for v, w in zip(main_run, p, strict=True)]
            pairs[n]["ci95"] = interval(diff, [r["source"] for r in rows])
    for k in range(N_FOLDS):
        def part(run):
            return [v for i, v in enumerate(run) if folds[i] == k]
        audits[k].update({name: sum(x["ndcg10"] for x in part(run)) / audits[k]["held"]
                          for name, run in {**all_runs, "cos10":baseline["cos10"]}.items()
                          if name != "full"})
    splits = {}
    examples = {}
    for agree in (False, True):
        ids = [i for i,r in enumerate(rows) if
               (r["x"]["seeds"][0] == max(r["x"]["raw"], key=r["local"].get)) == agree]
        splits[str(agree)] = dict(n=len(ids), **paired([main_run[i] for i in ids],
                                                       [baseline["cos10"][i] for i in ids]))
    for i, r in enumerate(rows):
        a, b = main_run[i], baseline["cos10"][i]
        if a["hit1"] != b["hit1"]:
            key = "gain" if a["hit1"] else "loss"
            examples.setdefault(key, dict(qid=r["qid"], fold=folds[i], weight=a["alpha"],
                                           cos10=b["ndcg10"], learned=a["ndcg10"]))
    report = dict(primary=MAIN, settings=SETTINGS, seed=SALT, folds=audits, metrics=metrics,
                  paired=pairs, agree=splits, examples=examples, weights_sha256=sha256(weights).hexdigest(),
                  per_query_sha256=sha256(payload).hexdigest(), numpy=np.__version__)
    write_once(out / "metrics.json", json.dumps(report, indent=2, allow_nan=False).encode())
    print(json.dumps(report, indent=2))
    print("Frozen bytes", len(weights), full)


if __name__ == "__main__":
    main()
