"""Single preset for r005 A1. Run from the repository root with BLAS threads set to 1."""
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

import method

SUB = Path(__file__).resolve().parent
ART = SUB.parent / "artifacts"
BON = SUB.parents[4]
sys.path.insert(0, str(BON))
from bon import check_rules
from panel import load_part, pretty, require, write_once

PREFIX = "r004/A4/0/"
N_FOLDS = 5
PENALTY = 0.005


def split(rows):
    sources = {r["source"] for r in rows}
    ordered = sorted(sources, key=lambda s: hashlib.sha256((PREFIX + s).encode()).digest())
    return {s: i % N_FOLDS for i, s in enumerate(ordered)}


def example(row):
    x, gold = row["x"], row["gold"]
    k = method.plan(x)
    require(method.doc(gold) == row["source"], "Positive/source mismatch")
    group = [c for c in k if method.doc(c) == row["source"]]
    if gold not in group or len(group) <= 1:
        return None
    return np.array([[x["raw"][c], row["local"][c]] for c in group]), group.index(gold)


def design(groups):
    """One center per group. One RMS per feature over all eligible training chunks."""
    centered = np.vstack([a - a.mean(axis=0) for a, _ in groups])
    rms = np.sqrt((centered ** 2).mean(axis=0))
    require(np.all(np.isfinite(rms) & (rms > 0)), "Unidentified feature")
    lengths = np.array([len(a) for a, _ in groups])
    starts = np.cumsum(lengths) - lengths
    gold = starts + np.array([i for _, i in groups])
    return rms, (centered / rms, lengths, starts, gold)


def objective(beta, data):
    x, lengths, starts, gold = data
    n = len(starts)
    z = x @ beta
    z -= np.repeat(np.maximum.reduceat(z, starts), lengths)
    exp = np.exp(z)
    denom = np.add.reduceat(exp, starts)
    loss = (np.log(denom) - z[gold]).mean() + PENALTY * (beta @ beta)
    p = exp / np.repeat(denom, lengths)
    px = x * p[:, None]
    means = np.add.reduceat(px, starts, axis=0)
    grad = (means - x[gold]).mean(axis=0) + 2 * PENALTY * beta
    hess = (x.T @ px - means.T @ means) / n + 2 * PENALTY * np.eye(2)
    return loss, grad, hess


def optimize(groups):
    rms, data = design(groups)
    beta = np.zeros(2)
    # Damped Newton steps on the strictly convex, regularized objective.
    for step in range(100):
        loss, grad, hess = objective(beta, data)
        norm = float(np.linalg.norm(grad))
        if norm <= 1e-8:
            return dict(weights=(beta / rms).tolist(), standardized=beta.tolist(),
                        rms=rms.tolist(), chunks=len(data[0]), penalty=PENALTY,
                        loss=float(loss), gradient=grad.tolist(), grad_norm=norm, steps=step)
        direction = np.linalg.solve(hess, grad)
        scale = 1.
        while scale > 2. ** -32:
            nxt = beta - scale * direction
            if objective(nxt, data)[0] <= loss - 1e-4 * scale * (grad @ direction):
                beta = nxt
                break
            scale *= .5
        else:
            raise RuntimeError("Newton line search failed")
    raise RuntimeError("Gradient tolerance missed")


def fit_split(rows, folds, fold):
    train = [r for r in rows if folds[r["source"]] != fold]
    heldout = [r for r in rows if folds[r["source"]] == fold]
    fitted, groups = [], []
    for r in train:
        group = example(r)
        if group is not None:
            fitted.append(r)
            groups.append(group)
    result = dict(fold=fold, prefix=PREFIX, folds=N_FOLDS, features=["D", "L"])
    for name, part in [("train", train), ("heldout", heldout), ("fit", fitted),
                       ("scored", heldout if fold is not None else rows)]:
        result[name + "_qids"] = [r["qid"] for r in part]
        result[name + "_sources"] = [r["source"] for r in part]
    require(not set(result["train_sources"]).intersection(result["heldout_sources"]),
            "Overlapping sources")
    require(set(result["fit_qids"]) <= set(result["train_qids"]), "Non-training example")
    return {**result, **optimize(groups)}


def main():
    check_rules(SUB.parents[2])
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        require(os.environ.get(var) == "1", f"Set {var}=1 before invoking Python")
    rows = load_part("explore")
    folds = split(rows)
    seen = set()
    for fold in [*range(N_FOLDS), None]:
        result = fit_split(rows, folds, fold)
        name = "full" if fold is None else f"fold{fold}"
        if fold is not None:
            require(not seen.intersection(result["heldout_qids"]), "Repeated holdout")
            seen.update(result["heldout_qids"])
        else:
            require(seen == set(result["train_qids"]), "Incomplete OOF coverage")
            write_once(SUB / "weights.bin", pretty({"weights": result["weights"]}))
        write_once(ART / "fit" / (name + ".json"), pretty(result))
        print(name, len(result["train_qids"]), len(result["heldout_qids"]),
              len(result["fit_qids"]), result["weights"], result["grad_norm"])


if __name__ == "__main__":
    main()
