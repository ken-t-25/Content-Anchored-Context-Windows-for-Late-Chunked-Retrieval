"""A2: one learned local weight for the whole query, with a fixed Cos10 budget."""

from functools import lru_cache
import json
import math
from pathlib import Path

FEATURES = (
    "query_log_chars", "pool_size", "raw_max", "raw_gap", "raw_top10_span",
    "local_max", "local_gap", "local_top10_span", "raw_regret", "local_regret",
    "local_leader_unseeded", "leader_adjacent", "raw_leader_adjacent_runner",
    "local_leader_adjacent_runner", "raw_leader_tokens", "local_leader_tokens",
    "seed_shift_mean", "seed_shift_std",
)


def plan(x):
    return list(x["raw"])


def features(x, local):
    raw, seeds, near, tokens = (x[k] for k in ("raw", "seeds", "near", "tokens"))
    if len(raw) < 10 or len(seeds) != 10 or len(set(seeds)) != 10 or raw.keys() != local.keys():
        raise ValueError("Need ten unique seeds and all Cos10 scores")
    if not all(math.isfinite(raw[i]) and math.isfinite(local[i]) for i in raw):
        raise ValueError("Invalid similarity")
    order = sorted(raw, key=local.__getitem__, reverse=True)
    i, j = seeds[:2]
    u, v = order[:2]

    def adjacent(a, b):
        return a != b and (b in near.get(a, ()) or a in near.get(b, ()))

    shift = [local[s] - raw[s] for s in seeds]
    mean = sum(shift) / len(shift)
    return (
        math.log1p(len(x["text"])), len(raw), raw[i], raw[i] - raw[j], raw[i] - raw[seeds[-1]],
        local[u], local[u] - local[v], local[u] - local[order[9]], raw[i] - raw[u],
        local[u] - local[i], int(u not in seeds), int(adjacent(i, u)), int(adjacent(i, j)),
        int(adjacent(u, v)), tokens[i], tokens[u], mean,
        math.sqrt(sum((d - mean) ** 2 for d in shift) / len(shift)),
    )


@lru_cache(maxsize=1)
def frozen():
    model = json.loads(Path(__file__).with_name("weights.bin").read_bytes())
    if tuple(model["features"]) != FEATURES:
        raise ValueError("Weight feature order mismatch")
    return model


def weight(values, model):
    parts = zip(values, model["mean"], model["scale"], model["coef"], strict=True)
    result = model["intercept"] + sum((a - b) / s * w for a, b, s, w in parts)
    if not math.isfinite(result):
        raise ValueError("Invalid local weight")
    return min(1.0, max(0.0, result))


def blend(x, local, alpha):
    raw = x["raw"]
    # Python's stable sort preserves the original corpus order on ties.
    return sorted(raw, key=lambda i: (1 - alpha) * raw[i] + alpha * local[i], reverse=True)[:10]


def rank(x, local):
    return blend(x, local, weight(features(x, local), frozen()))
