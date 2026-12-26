"""Build controls and five-fold predictions first, then fit the frozen binary."""
import argparse
import gzip
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

import method as m

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
import bon
from evaluate import measure, summarize
from panel import digest, encode, load_part, pretty, require, write_once


FOLDS = 5
PREFIX = "csc2508/bon/r003/A4/fold/0/"
PRIOR = np.array([1., 1., 1., 0., 0., 0., 0., 0.])
RIDGE = 10.
CONTROLS = {"zero": 0., "half": 1.5, "full": 3.}


def partition(sources):
    ids = sorted(set(sources), key=lambda s: (digest((PREFIX + s).encode()), s))
    fold = {s: i % FOLDS for i, s in enumerate(ids)}
    return np.array([fold[s] for s in sources])


def fit(design, targets):
    """Penalized conditional likelihood over K. Padded rows have zero mass."""
    n, width, p = design.shape
    invalid = np.isnan(design[:, :, 0])
    x = np.nan_to_num(design, nan=0.).reshape(-1, p)
    coef = PRIOR.copy()

    def objective(w):
        scores = (x @ w).reshape(n, width)
        scores[invalid] = -np.inf
        scores -= scores.max(1, keepdims=True)
        probs = np.exp(scores)
        den = probs.sum(1)
        penalty = .5 * RIDGE * np.sum((w - PRIOR)**2)
        value = np.sum(np.log(den) - scores[np.arange(n), targets]) + penalty
        return value, probs / den[:, None]

    for _ in range(30):
        value, probs = objective(coef)
        exp_x = probs.reshape(-1, 1) * x
        mean = exp_x.reshape(n, width, p).sum(1)
        hess = x.T @ exp_x - mean.T @ mean + RIDGE * np.eye(p)
        probs[np.arange(n), targets] -= 1
        grad = x.T @ probs.ravel() + RIDGE * (coef - PRIOR)
        step = np.linalg.solve(hess, grad)
        if max(abs(step)) < 1.e-9:
            w = tuple(round(float(a), 9) for a in coef)
            require(w[0] > 0, "Fitted within-source order is reversed")
            return w
        while objective(coef - step)[0] > value + 1.e-9:
            step *= .5
        coef -= step
    raise RuntimeError("Newton iteration did not converge")


def prepare(rows):
    design = np.full((len(rows), 14, len(PRIOR)), np.nan)
    y = np.full(len(rows), -1, int)
    cache = []
    for i, r in enumerate(rows):
        x = r["x"]
        k = m.plan(x)
        f, top, z = m.features(x, {c: r["local"][c] for c in k})
        cache.append((k, f, top, z))
        if r["gold"] in k:
            y[i] = k.index(r["gold"])
            for j, c in enumerate(k):
                d = m.doc(c)
                design[i, j] = ((f[c] - top[d]) / m.UNIT, *z[d])
    return design, y, cache


def save(folder, details, baseline):
    payload = b"".join(map(encode, details))
    stats = summarize([r["candidate"] for r in details], baseline)
    summary = dict(n_queries=len(details), metrics=stats, per_query_sha256=digest(payload))
    write_once(folder / "per_query.jsonl.gz", gzip.compress(payload, mtime=0))
    write_once(folder / "metrics.json", pretty(summary))
    print(folder.name, summary)


def build(dest):
    bon.check_rules(bon.folder("r003"))
    rows = load_part("explore")
    art = dest / "artifacts"
    out = dest / "submission" / "weights.bin"
    for path in [out, art / "oof", *(art / c for c in CONTROLS)]:
        require(not path.exists(), f"Use an empty output location: {path}")
    sources = [r["source"] for r in rows]
    folds = partition(sources)
    design, y, cache = prepare(rows)
    meta = []
    for fold in range(FOLDS):
        held = np.flatnonzero(folds == fold)
        train = np.flatnonzero((folds != fold) & (y >= 0))
        exclude = {sources[i] for i in held}
        require(not exclude.intersection(sources[i] for i in train), "Held-out source in fit")
        w = fit(design[train], y[train])
        candidates = {d for i in train for d in cache[i][2]}
        meta.append(dict(fold=fold, n_fit=len(train), n_held=len(held), weights=w,
                         held_sources_seen_as_candidates=len(exclude & candidates),
                         fit_sources_sha256=digest(encode(sorted(sources[i] for i in train)))))
    details = {name: [] for name in [*CONTROLS, "oof"]}
    baseline = []
    for i, (r, (k, f, top, z)) in enumerate(zip(rows, cache, strict=True)):
        x = r["x"]
        fold = int(folds[i])
        baseline.append(measure(r, x["seeds"], []))
        t = x["raw"][x["seeds"][-1]]
        g = {d: max(0., v - t) for d, v in m.peaks(x).items()}
        bonuses = {name: {d: a * g[d] for d in g} for name, a in CONTROLS.items()}
        bonuses["oof"] = m.offsets(top, z, meta[fold]["weights"])
        for name, bonus in bonuses.items():
            ranked = m.order(x["raw"], f, bonus)
            details[name].append(dict(qid=r["qid"], source=r["source"], fold=fold,
                                      requested=k, ranking=ranked, candidate=measure(r, ranked, k)))
    for name, data in details.items():
        save(art / name, data, baseline)
    write_once(art / "oof" / "folds.json", pretty(dict(prefix=PREFIX, folds=meta)))
    start = perf_counter()
    w = fit(design[y >= 0], y[y >= 0])
    payload = m.PARAMS.pack(*w)
    write_once(out, payload)
    print("refit", float(perf_counter() - start), int((y >= 0).sum()), w, digest(payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, help="A4 root for first run, otherwise fresh scratch path")
    start_time = perf_counter()
    build(parser.parse_args().dest)
    print("total seconds", perf_counter() - start_time)
