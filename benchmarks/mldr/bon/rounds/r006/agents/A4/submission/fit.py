"""Training only. Every training group is one source-positive document."""
import hashlib

import numpy as np

import method


def make_folds(sources, config):
    """Hash only unique source IDs, then deal cyclically for balanced folds."""
    def key(source):
        return hashlib.sha256((config["fold_prefix"] + source).encode()).digest(), source

    ordered = sorted(set(sources), key=key)
    return {source: i % config["folds"] for i, source in enumerate(ordered)}


def training_group(x, local, gold):
    if gold not in local:
        return None
    group = [c for c in x["raw"] if c in local and method.doc(c) == method.doc(gold)]
    if len(group) == 1:
        return None
    rows = method.features(x, local)
    return np.array([rows[c] for c in group], dtype=np.float64), group.index(gold)


def fit(groups, config):
    """Minimize mean conditional log loss with L2 on standardized coefficients."""
    counts = np.array([len(x) for x, _ in groups])
    n = len(counts)
    starts = np.cumsum(counts) - counts
    index = np.repeat(np.arange(n), counts)
    positive = starts + [i for _, i in groups]

    # Only eligible groups from this training partition enter the transformation.
    z = np.vstack([x - x.mean(axis=0) for x, _ in groups])
    rms = np.sqrt(np.mean(z ** 2, axis=0))
    rms[rms == 0] = 1.0
    z /= rms
    lam = config["ridge"]

    def objective(w):
        score = z @ w
        score -= np.maximum.reduceat(score, starts)[index]
        exp = np.exp(score)
        norm = np.add.reduceat(exp, starts)
        nll = (np.log(norm) - score[positive]).mean()
        return float(nll + (lam / 2) * (w @ w)), exp / norm[index]

    w = np.zeros(z.shape[1])
    for step in range(config["max_steps"] + 1):
        loss, p = objective(w)
        weighted = z * p[:, None]
        expected = np.add.reduceat(weighted, starts, axis=0)
        grad = (expected - z[positive]).mean(axis=0) + lam * w
        error = float(abs(grad).max())
        if error <= config["gradient_tolerance"]:
            return dict(features=list(method.FEATURES), groups=n, segments=len(z),
                        rms=rms.tolist(), standardized=w.tolist(), weights=(w / rms).tolist(),
                        loss=loss, iterations=step, max_abs_gradient=error)
        covariance = z.T @ weighted - expected.T @ expected
        direction = np.linalg.solve(covariance / n + lam * np.eye(len(w)), grad)
        rate = 1.0
        while rate > 1e-10:
            proposal = w - rate * direction
            if objective(proposal)[0] <= loss - 1e-4 * rate * (grad @ direction) + 1e-15:
                w = proposal
                break
            rate *= 0.5
        else:
            raise ArithmeticError("Newton line search failed")
    raise ArithmeticError("Conditional logit did not converge")
