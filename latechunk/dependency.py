"""Deterministic, content-local boundaries with directed context dependency scores."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
import math
import re

import torch

from .anchored import AnchoredGroup, AnchoredGroups
from .encoding import _template_special_counts
from .group_encoding import group_input

_WORD = re.compile(r"[^\W_]+")
_REFERENCES = frozenset("it its he his she her they their this that these those such here there".split())
_LINKS = frozenset("also however therefore consequently moreover instead furthermore similarly meanwhile".split())
FEATURES = ("bias", "donor_on_left", "reference_start", "connective_start", "continuation",
            "target_heading", "target_short", "missing_names", "shared_terms", "donor_heading")


def _heading(text):
    first = text.split("\n", 1)[0].strip()
    return bool(first and (first.startswith("#") or
                (("\n" in text or len(text.split()) <= 5) and len(first.split()) <= 8
                 and not first.endswith((".", "?", "!")))))


def features(donor: str, target: str, donor_on_left: bool) -> tuple[float, ...]:
    """Only local raw text and direction. No query, label, chunk ID or document ordinal."""
    donor, target = donor.strip(), target.strip()
    a, b = _WORD.findall(donor), _WORD.findall(target)
    first = b[0].casefold() if b else ""
    names = {w for w in a if len(w) > 1 and w[0].isupper()}
    own = {w.casefold() for w in b if len(w) > 3}
    shared = own.intersection(w.casefold() for w in a)
    continues = (donor_on_left and bool(donor and target)
                 and (target[0].islower() or donor[-1] not in ".?!。！？"))
    return (1.0, float(donor_on_left), float(first in _REFERENCES), float(first in _LINKS),
            float(continues), float(_heading(target)), float(len(b) < 32),
            min(1.0, len(names.difference(b)) / 4), len(shared) / max(1, len(own)),
            float(_heading(donor)))


# Explicit, untrained initialization. Fitting replaces every coefficient including the bias.
RULE_WEIGHTS = (-1.7, .3, 1.4, .8, 1.1, -1.4, .25, .4, .45, .4)


@dataclass(frozen=True)
class BoundaryRule:
    weights: tuple[float, ...] = RULE_WEIGHTS
    p_min: float = 0.025
    p_max: float = 0.225
    seed: int = 0

    def __post_init__(self):
        object.__setattr__(self, "weights", tuple(self.weights))
        if len(self.weights) != len(FEATURES) or not all(map(math.isfinite, self.weights)):
            raise ValueError("Expected one finite coefficient per dependency feature")
        if not 0 <= self.p_min <= self.p_max <= 1 or not 0 <= self.seed < 2**64:
            raise ValueError("Invalid cut probabilities or seed")

    def probability(self, left: str, right: str) -> float:
        if self.p_min == self.p_max:
            return self.p_min
        logits = (sum(w * x for w, x in zip(self.weights, v, strict=True))
                  for v in (features(left, right, True), features(right, left, False)))
        # Protect the boundary if either chunk needs the other.
        z = max(logits)
        dependency = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
        return self.p_min + (self.p_max - self.p_min) * (1 - dependency)

    def cut(self, left: str, right: str) -> bool:
        key = self.seed.to_bytes(8, "big") if self.seed else b""
        digest = blake2b(left.encode("utf-8"), key=key, digest_size=8).digest()
        return int.from_bytes(digest, "big") < int(self.probability(left, right) * 2**64)


def plan_dependency(encoder, chunks, *, token_cap: int, rule: BoundaryRule):
    """Cut after marked chunks or before overflow. Never split a retrieval unit."""
    tok = encoder.tokenizer
    specials = sum(_template_special_counts(tok))
    budget = min(encoder.max_length, token_cap) - specials
    if budget <= 0:
        raise ValueError("Token cap must leave room for content")
    if len(set(c.chunk_id for c in chunks)) != len(chunks):
        raise ValueError("Duplicate retrieval chunk ID")
    groups = []
    start = used = 0
    for i, chunk in enumerate(chunks):
        size = len(chunk.token_ids)
        if size + specials > encoder.max_length:
            raise ValueError(f"Chunk {chunk.chunk_id!r} exceeds the model limit")
        used += size
        if i + 1 < len(chunks):
            nxt = chunks[i+1]
            if used + len(nxt.token_ids) <= budget and not rule.cut(chunk.text, nxt.text):
                continue
        members = chunks[start:i+1]
        inputs = group_input(tok, [c.token_ids for c in members])
        groups.append(AnchoredGroup(tuple(c.chunk_id for c in members), inputs))
        start, used = i + 1, 0
    return groups


class DependencyGroups(AnchoredGroups):
    """Use the project's exact incremental cache with the adaptive partition."""

    def __init__(self, encoder, chunks, *, rule: BoundaryRule, token_cap=4096, batch_size=8):
        if not hasattr(AnchoredGroups, "_groups"):
            raise RuntimeError("This checkout lacks the alternate grouping hook in AnchoredGroups")
        self.rule = rule
        super().__init__(encoder, chunks, token_cap=token_cap, batch_size=batch_size)

    def _groups(self, chunks, prefix):
        if prefix:
            raise ValueError("Dependency groups do not use a prefix")
        return plan_dependency(self._encoder, chunks, token_cap=self._token_cap, rule=self.rule)


def fit_weights(examples, *, device: str) -> tuple[float, ...]:
    """Fit L2-regularized logistic regression on (feature tuple, positive-gain flag)."""
    x, y = zip(*examples, strict=True) if examples else ((), ())
    if set(y) != {0, 1}:
        raise ValueError("Fitting requires both helpful and non-helpful training pairs")
    x = torch.tensor(x, dtype=torch.float64, device=device)
    y = torch.tensor(y, dtype=torch.float64, device=device)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not torch.isfinite(x).all():
        raise ValueError("Malformed dependency training features")
    w = x.new_zeros(x.shape[1])
    penalty = torch.eye(len(w), dtype=x.dtype, device=device)
    penalty[0, 0] = 0
    for _ in range(12):
        p = torch.sigmoid(x @ w)
        grad = x.T @ (p - y) + penalty @ w
        hess = (x.T * (p * (1 - p))) @ x + penalty
        w = w - torch.linalg.solve(hess, grad)
    if not torch.isfinite(w).all():
        raise ValueError("Dependency fitting failed")
    return tuple(w.tolist())
