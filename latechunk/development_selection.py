"""Compare completed development measurements and freeze selected policy settings."""

from __future__ import annotations

from dataclasses import asdict
from math import isfinite

from .study_data import StudyDataset, fingerprint
from .study_experiment import (
    CONFIG_SCHEMA,
    CONTEXT_CAPS,
    POLICIES,
    StudyConfig,
    encoder_provenance,
    resolve_policy_configs,
    source_paired_bootstrap,
    validate_phase,
)

NDCG = "ndcg@10"
RECALL = "recall@10"
COSTS = ("input_tokens", "encode_seconds")
MEASUREMENTS = (NDCG, RECALL, "encode_seconds", "input_tokens", "encoder_calls", "encoding_groups", "chunks")
PROVENANCE = ("encoder", "coverage", "fingerprints")
DEFAULT_QUALITY_TOLERANCE = 0.01


def variant_grid(caps: tuple[int, ...] = CONTEXT_CAPS) -> list[dict]:
    """List each planned variation once. Invariant policies have a single row."""
    variants = [{"variant_id": policy, "policy": policy, "config": {}}
                for policy in ("naive", "naive_prefix", "late")]
    for cap in caps:
        for policy in ("local_contextual", "sticky"):
            variants.append({
                "variant_id": f"{policy}-cap{cap}", "policy": policy, "config": {"context_cap": cap},
            })
        for overlap in (cap // 8, cap // 4):
            variants.append({
                "variant_id": f"long_late-cap{cap}-overlap{overlap}",
                "policy": "long_late", "config": {"context_cap": cap, "overlap": overlap},
            })
        for anchor_k in (4, 8):
            for prefix in (False, True):
                variants.append({
                    "variant_id": f"content_anchored-cap{cap}-k{anchor_k}-prefix{int(prefix)}",
                    "policy": "content_anchored",
                    "config": {"context_cap": cap, "anchor_k": anchor_k, "anchor_prefix": prefix},
                })
    return variants


def _index_variants(rows) -> dict[str, dict]:
    indexed = {}
    for row in rows:
        variant_id = row["variant_id"]
        if not isinstance(variant_id, str) or not variant_id or variant_id in indexed:
            raise ValueError(f"Require unique nonempty variant IDs, got {variant_id!r}")
        if row["policy"] not in POLICIES or not isinstance(row["config"], dict):
            raise ValueError(f"Unknown policy or invalid configuration for {variant_id}")
        indexed[variant_id] = row
    return indexed


def _measurements(row: dict) -> dict:
    if missing := set(MEASUREMENTS) - row.keys():
        raise ValueError(f"{row['variant_id']} lacks standalone measurements: {sorted(missing)}")
    values = {key: row[key] for key in MEASUREMENTS}
    for metric in (NDCG, RECALL, "encode_seconds"):
        value = values[metric]
        if type(value) not in (float, int) or not isfinite(value) or value < 0 or (metric != "encode_seconds" and value > 1):
            raise ValueError(f"{row['variant_id']} has invalid {metric}: {value!r}")
    for metric in ("input_tokens", "encoder_calls", "encoding_groups", "chunks"):
        value = values[metric]
        if type(value) is not int or value < 1:
            raise ValueError(f"{row['variant_id']} requires positive standalone {metric}: {value!r}")
    return values


def _pareto(rows: list[dict], cost: str) -> list[str]:
    ordered = sorted(rows, key=lambda row: (row[cost], -row[NDCG], row["variant_id"]))
    frontier = []
    best_quality, first_cost_for_quality = -1.0, None
    for row in ordered:
        quality = row[NDCG]
        if quality > best_quality:
            best_quality, first_cost_for_quality = quality, row[cost]
        if quality == best_quality and row[cost] == first_cost_for_quality:
            frontier.append(row["variant_id"])
    return frontier


def _select(rows: list[dict], quality_tolerance: float) -> dict:
    choices = {}
    for policy in POLICIES:
        candidates = [row for row in rows if row["policy"] == policy]
        if candidates:
            best_quality = max(row[NDCG] for row in candidates)
            eligible = [row for row in candidates if row[NDCG] + quality_tolerance >= best_quality]
            chosen = min(eligible, key=lambda row: (row["input_tokens"], -row[NDCG], -row[RECALL], row["variant_id"]))
            choices[policy] = {
                "variant_id": chosen["variant_id"],
                "policy_config": chosen["policy_config"],
                "best_policy_ndcg@10": best_quality,
                "ndcg_gap_from_best": best_quality - chosen[NDCG],
                **{metric: chosen[metric] for metric in MEASUREMENTS},
            }
    return choices


def _profile(rows: list[dict], quality_tolerance: float) -> dict:
    return {
        "pareto": {cost: _pareto(rows, cost) for cost in COSTS},
        "pareto_by_policy": {
            policy: {cost: _pareto([row for row in rows if row["policy"] == policy], cost) for cost in COSTS}
            for policy in POLICIES
        },
        "selected": _select(rows, quality_tolerance),
    }


def _paired_difference(selected: dict, observed: dict, cache: dict) -> dict | None:
    if not {"content_anchored", "long_late"} <= selected.keys():
        return None
    pair = tuple(selected[policy]["variant_id"] for policy in ("content_anchored", "long_late"))
    if pair not in cache:
        anchored, positional = (observed[variant_id].get("per_query") for variant_id in pair)
        cache[pair] = None if not anchored or not positional else {
            "content_anchored": pair[0],
            "long_late": pair[1],
            "metrics": {
                metric: source_paired_bootstrap(anchored, positional, metric)
                for metric in (NDCG, RECALL)
            },
        }
    return cache[pair]


def summarize_development(rows, *, expected=None, quality_tolerance: float = DEFAULT_QUALITY_TOLERANCE,
                          caps: tuple[int, ...] = CONTEXT_CAPS) -> dict:
    """Summarize matched development data, surfacing every missing or failed variant."""
    if not isfinite(quality_tolerance) or not 0 <= quality_tolerance <= 1:
        raise ValueError("quality_tolerance must be between 0 and 1")
    planned = _index_variants(variant_grid(caps) if expected is None else expected)
    if not planned:
        raise ValueError("Expected variants must be nonempty")
    observed = _index_variants(rows)
    if unexpected := observed.keys() - planned.keys():
        raise ValueError(f"Unexpected variants: {sorted(unexpected)}")
    complete, unfinished, provenance = [], [], None
    base_study_config = None
    for variant_id, specification in planned.items():
        row = observed.get(variant_id)
        if row is None:
            unfinished.append(specification | {"status": "missing"})
            continue
        overrides = specification["config"]
        reported_config = row.get("policy_overrides", row["config"])
        if row["policy"] != specification["policy"] or any(
            reported_config.get(key) != value for key, value in overrides.items()
        ):
            raise ValueError(f"Recorded configuration does not match the plan for {variant_id}")
        if row["status"] != "complete":
            unfinished.append(specification | {"status": row["status"], "error": row.get("error")})
            continue
        if row.get("phase", "development") != "development":
            raise ValueError(f"{variant_id} is not a development measurement")
        if missing := set(PROVENANCE) - row.keys():
            raise ValueError(f"{variant_id} lacks study provenance: {sorted(missing)}")
        identity = {key: row[key] for key in PROVENANCE}
        row_base_config = row.get("base_study_config")
        if provenance is None:
            provenance = identity
            base_study_config = row_base_config
        elif identity != provenance:
            raise ValueError(f"Mismatched study coverage, fingerprints, or encoder for {variant_id}")
        elif row_base_config != base_study_config:
            raise ValueError(f"Mismatched common study configuration for {variant_id}")
        measured = _measurements(row)
        if measured["chunks"] != identity["coverage"]["eligible_chunks"]:
            raise ValueError(f"{variant_id} did not index the shared eligible chunks")
        complete.append({
            "variant_id": variant_id,
            "policy": row["policy"],
            "config": row["config"],
            "policy_config": overrides,
            "status": "complete",
            "reused_from": row.get("reused_from"),
            **measured,
        })
    profiles = {"overall": _profile(complete, quality_tolerance)}
    for cap in caps:
        matching = [row for row in complete if row["policy_config"].get("context_cap", cap) == cap]
        profiles[str(cap)] = _profile(matching, quality_tolerance)
    paired_cache = {}
    for profile in profiles.values():
        profile["content_anchored_vs_long_late"] = _paired_difference(profile["selected"], observed, paired_cache)
    return {
        "status": "complete" if not unfinished else "incomplete",
        "expected_variants": len(planned),
        "completed_variants": len(complete),
        "provenance": provenance,
        "base_study_config": base_study_config,
        "selection_rule": {
            "ndcg_tolerance": quality_tolerance,
            "within": "Each policy's highest development nDCG@10 within the profile",
            "order": ["lowest input_tokens", "highest ndcg@10", "highest recall@10", "variant_id"],
            "pareto_objectives": {"maximize": NDCG, "minimize_separately": list(COSTS)},
        },
        "variants": complete,
        "unfinished": unfinished,
        "profiles": profiles,
    }


def frozen_policy_settings(frozen: dict, method: str) -> dict:
    """Read exact selected overrides, allowing earlier single-config study files."""
    if method not in POLICIES:
        raise ValueError(f"Unknown study policy {method!r}")
    return dict(frozen.get("policy_configs", {}).get(method, {}))


def freeze_development(
    summary: dict, *, dataset: StudyDataset, encoder_settings: dict, encoder,
    base_config: StudyConfig, context_cap: int | None = None,
) -> dict:
    """Build the standard frozen payload with independently selected policy overrides."""
    validate_phase("development", dataset)
    if summary["status"] != "complete" or summary["unfinished"]:
        raise ValueError("Cannot freeze selection before all planned development variants complete")
    if context_cap is not None and context_cap not in CONTEXT_CAPS:
        raise ValueError(f"No development profile for context cap {context_cap}")
    profile_name = "overall" if context_cap is None else str(context_cap)
    selected = summary["profiles"][profile_name]["selected"]
    if set(selected) != set(POLICIES):
        raise ValueError("Frozen selection requires one completed variant for every policy")
    recorded_base = summary.get("base_study_config")
    if recorded_base is not None and recorded_base != asdict(base_config):
        raise ValueError("Frozen selection common study configuration differs from its development checkpoints")
    verified_encoder = encoder_provenance(encoder)
    identity = {"coverage": dataset.coverage, "fingerprints": dataset.fingerprints, "encoder": verified_encoder}
    if summary["provenance"] != identity or not dataset.documents or not dataset.queries:
        raise ValueError("Frozen selection inputs differ from the completed development evaluation")
    overrides = {policy: selected[policy]["policy_config"] for policy in POLICIES}
    for config in resolve_policy_configs(base_config, overrides).values():
        config.validate(encoder.max_length)
    settings = encoder_settings | {
        key: verified_encoder[key] for key in ("model", "max_length", "model_revision", "tokenizer_revision")
        if verified_encoder[key] is not None
    }
    return {
        "schema": CONFIG_SCHEMA,
        "dataset": dataset.dataset,
        "development_split": dataset.split,
        "development_fingerprints": dataset.fingerprints,
        "development_query_text_hashes": sorted({fingerprint(query.text) for query in dataset.queries}),
        "study_config": asdict(base_config),
        "policy_configs": overrides,
        "encoder_settings": settings,
        "encoder_provenance": verified_encoder,
        "development_selection": {
            "profile": profile_name,
            "rule": summary["selection_rule"],
            "selected": selected,
            "comparison_summary_sha256": fingerprint(summary),
        },
    }
