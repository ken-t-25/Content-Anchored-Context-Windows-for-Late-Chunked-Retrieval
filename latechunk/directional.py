"""Query-time, one-hop contextual rescoring on an independent chunk index."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import ceil, isfinite
from time import perf_counter
from typing import Mapping, Sequence

import torch

from .anchored import AnchoredChunk
from .encoding import _template_special_counts, _validate_batch_size
from .group_encoding import GroupInput, encode_group_inputs, encoder_cache_identity, group_input
from .sticky import RefreshStats


def directional_gain(donor_delta: float, target_delta: float) -> float:
    """Remove a shared improvement. A donor losing score is not evidence for the target."""
    return max(0.0, target_delta - max(0.0, donor_delta))


def one_hop(seeds, order, adjacent):
    """Map each in-order pair to all requested directions, without expanding recursively."""
    incoming = {}
    candidates = set(seeds)
    for key in seeds:
        for other in adjacent[key]:
            edge = (key, other) if order[key] < order[other] else (other, key)
            incoming.setdefault(edge, []).append((key, other))
            candidates.add(other)
    return sorted(candidates, key=order.__getitem__), incoming


@dataclass(frozen=True)
class PairWork:
    requested: int
    over_cap: int
    cache_hits: int
    new_layouts: int
    encoder_calls: int
    input_tokens: int
    encode_seconds: float


@dataclass(frozen=True)
class RerankResult:
    seeds: list[str]
    candidates: list[str]
    rankings: dict[str, list[str]]
    scores: dict[str, dict[str, float]]
    work: PairWork


class DirectionalIndex:
    """One vector per native chunk, plus a bounded cache of query-independent pair rows.

    Refresh takes the entire ordered snapshot. Only changed independent inputs are
    encoded. The adjacency map is rebuilt, so deleted edges cannot be traversed.
    Cached rows are addressed by exact wrapped tokens AND pooling spans.
    """

    def __init__(self, encoder, *, pair_cap: int = 4096, batch_size: int = 8, cache_size: int = 4096):
        _validate_batch_size(batch_size)
        if pair_cap <= sum(_template_special_counts(encoder.tokenizer)) or cache_size < 0:
            raise ValueError("Invalid pair cap or cache capacity")
        self.encoder = encoder
        self.pair_cap = pair_cap
        self.batch_size = batch_size
        self.cache_size = cache_size
        self._identity = None
        self._base = {}
        self._pairs: OrderedDict[GroupInput, torch.Tensor] = OrderedDict()
        self._tokens = {}
        self.ids = ()
        self.matrix = None

    @property
    def cached_pairs(self):
        return len(self._pairs)

    def refresh(self, documents: Mapping[str, Sequence[AnchoredChunk]]) -> RefreshStats:
        start = perf_counter()
        identity = encoder_cache_identity(self.encoder)
        current = self._identity == identity
        tok = self.encoder.tokenizer
        specials = sum(_template_special_counts(tok))
        tokens, adjacent = {}, {}
        for chunks in documents.values():
            keys = [c.chunk_id for c in chunks]
            for i, c in enumerate(chunks):
                if c.chunk_id in tokens:
                    raise ValueError("Duplicate retrieval chunk ID")
                if len(c.token_ids) + specials > self.encoder.max_length:
                    raise ValueError(f"Chunk {c.chunk_id!r} exceeds the model limit")
                tokens[c.chunk_id] = c.token_ids
                adjacent[c.chunk_id] = keys[max(0, i-1):i] + keys[i+1:i+2]
        changed = [k for k, v in tokens.items() if not current or self._tokens.get(k) != v]
        removed = len(self._tokens.keys() - tokens.keys())
        base = self._base if current else {}
        live = dict.fromkeys(tokens.values())
        missing = [x for x in live if x not in base]
        inputs = [group_input(tok, [x]) for x in missing]
        encode_start = perf_counter()
        rows = encode_group_inputs(self.encoder, inputs, self.batch_size)
        write_start = perf_counter()
        fresh = {key: base[key] for key in live if key in base}
        fresh.update((key, row[0]) for key, row in zip(missing, rows, strict=True))
        if not current:
            self._pairs.clear()
        if not current or tuple(tokens) != self.ids:
            self.matrix = torch.stack([fresh[t] for t in tokens.values()]) if tokens else None
        elif changed:
            for key in changed:
                self.matrix[self._order[key]] = fresh[tokens[key]]
        self.ids = tuple(tokens)
        self._order = {key: i for i, key in enumerate(tokens)}
        self._tokens, self._adjacent, self._base = tokens, adjacent, fresh
        self._identity = identity
        end = perf_counter()
        return RefreshStats(len(inputs), sum(len(x.token_ids) for x in inputs),
                            ceil(len(missing) / self.batch_size), len(changed), removed,
                            encode_start-start, write_start-encode_start, end-write_start, end-start)

    def _check(self):
        if self._identity != encoder_cache_identity(self.encoder):
            raise RuntimeError("Refresh the index after an encoder or tokenizer change")
        if not self.ids:
            raise ValueError("Empty index")

    def _context(self, edges):
        layouts = {}
        cached = {}
        for edge in edges:
            unit = group_input(self.encoder.tokenizer, [self._tokens[k] for k in edge])
            if len(unit.token_ids) > min(self.pair_cap, self.encoder.max_length):
                continue
            layouts[edge] = unit
            if unit in self._pairs:
                cached[unit] = self._pairs[unit]
                self._pairs.move_to_end(unit)
        pending = list(dict.fromkeys(v for v in layouts.values() if v not in cached))
        unique = {v.token_ids for v in pending}
        started = perf_counter()
        rows = encode_group_inputs(self.encoder, pending, self.batch_size)
        elapsed = perf_counter() - started
        resolved = {**cached, **dict(zip(pending, rows, strict=True))}
        if self.cache_size:
            self._pairs.update(resolved)
            while len(self._pairs) > self.cache_size:
                self._pairs.popitem(last=False)
        work = PairWork(len(edges), len(edges)-len(layouts), len(cached), len(pending),
                        ceil(len(unique)/self.batch_size), sum(map(len, unique)), elapsed)
        return {edge: resolved[v] for edge, v in layouts.items()}, work

    def rank(self, query: torch.Tensor, *, k: int = 10, weight: float = 1.0,
             neighbor_weight: float = 0.5) -> RerankResult:
        """Compare all scores on exactly the same directed one-hop candidate set."""
        self._check()
        if k <= 0 or not isfinite(weight) or weight < 0 or not 0 <= neighbor_weight <= 1:
            raise ValueError("Invalid k or score weights")
        if query.shape != self.matrix.shape[1:] or not torch.isfinite(query).all():
            raise ValueError("Expected one finite query vector")
        base = self.matrix @ query
        if not torch.isfinite(base).all():
            raise ValueError("Non-finite independent scores")
        first = torch.argsort(base, descending=True, stable=True)[:k].tolist()
        seeds = [self.ids[i] for i in first]
        # Directions follow the seed, but the encoder always reads document order.
        candidates, incoming = one_hop(seeds, self._order, self._adjacent)
        raw = {key: float(base[self._order[key]]) for key in candidates}
        joint, work = self._context(incoming)
        scores = {method: raw.copy() for method in
                  ("naive", "neighbor_score", "joint", "positive_gain", "directional")}
        # Max over donors prevents a target with two retrieved neighbors getting
        # two bonuses. Never borrow a neighbor's already-adjusted score.
        joint_targets = {}
        for edge, vectors in joint.items():
            pair = dict(zip(edge, (vectors @ query).tolist(), strict=True))
            if not all(map(isfinite, pair.values())):
                raise ValueError("Non-finite contextual scores")
            for a, b in incoming[edge]:
                da, db = pair[a]-raw[a], pair[b]-raw[b]
                joint_targets[b] = max(joint_targets.get(b, -float("inf")), pair[b])
                for method, bonus in (
                    ("neighbor_score", neighbor_weight * max(0.0, raw[a]-raw[b])),
                    ("positive_gain", weight * max(0.0, db)),
                    ("directional", weight * directional_gain(da, db)),
                ):
                    scores[method][b] = max(scores[method][b], raw[b] + bonus)
        scores["joint"].update(joint_targets)
        rankings = {name: sorted(candidates, key=values.get, reverse=True)[:k]
                    for name, values in scores.items()}
        return RerankResult(seeds, candidates, rankings, scores, work)
