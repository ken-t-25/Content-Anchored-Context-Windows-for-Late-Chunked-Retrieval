from dataclasses import asdict

import pytest
import torch

from latechunk.development_data import atomic_json
from latechunk.study_experiment import CONFIG_SCHEMA, POLICIES, StudyConfig
from scripts.run_mldr_heldout import PROFILES, check_vectors, compare, frozen_plan


def write_profiles(root):
    for name in PROFILES:
        cap = 4096 if name == "overall" else int(name.removeprefix("cap"))
        configs = {policy: {} for policy in POLICIES}
        configs["long_late"] = {"context_cap": cap, "overlap": cap // 8}
        configs["content_anchored"] = {"context_cap": cap, "anchor_k": 8, "anchor_prefix": False}
        selected = {
            policy: {"variant_id": f"{policy}-{cap}" if config else policy, "policy_config": config}
            for policy, config in configs.items()
        }
        frozen = {
            "schema": CONFIG_SCHEMA, "dataset": "conteb-mldr", "development_split": "train",
            "development_fingerprints": {}, "development_query_text_hashes": ["hash"],
            "encoder_settings": {"max_length": 8192}, "encoder_provenance": {},
            "study_config": asdict(StudyConfig()), "policy_configs": configs,
            "development_selection": {"profile": name.removeprefix("cap"), "selected": selected,
                                      "comparison_summary_sha256": "summary"},
        }
        atomic_json(root / f"frozen-{name}.json", frozen)


def test_reuse_only_identical_frozen_settings(tmp_path):
    write_profiles(tmp_path)
    profiles, variants = frozen_plan(tmp_path)
    assert len(variants) == 5 + 2 * 3
    assert variants["long_late-4096"][1].overlap == 512
    changed = profiles["cap4096"]
    changed["policy_configs"]["long_late"]["overlap"] = 1024
    changed["development_selection"]["selected"]["long_late"]["policy_config"]["overlap"] = 1024
    atomic_json(tmp_path / "frozen-cap4096.json", changed)
    with pytest.raises(ValueError, match="Conflicting settings"):
        frozen_plan(tmp_path)


@pytest.mark.parametrize("loss,passes", [(0.01, True), (0.02, False), (0.03, False)])
def test_heldout_margin_is_strict_and_source_clustered(tmp_path, loss, passes):
    write_profiles(tmp_path)
    profiles, _ = frozen_plan(tmp_path)
    results = {}
    for key, value in [("content_anchored-4096", 0.0), ("long_late-4096", loss)]:
        results[key] = {"per_query": {
            i: {"source_doc_id": source, "ndcg@10": value, "recall@10": 1.0}
            for i, source in enumerate(("doc1", "doc1", "doc2"))
        }}
    summary = compare(profiles["overall"], results)
    assert summary["noninferiority"]["meets_threshold"] is passes
    assert summary["content_anchored_vs_long_late_source_paired_bootstrap"]["ndcg@10"]["sources"] == 2


def test_embedding_checks_reject_missing_and_invalid_rows():
    check_vectors(torch.eye(2), 2, 2)
    with pytest.raises(ValueError):
        check_vectors(torch.eye(2), 3, 2)
    with pytest.raises(ValueError):
        check_vectors(torch.tensor([[float("nan")]]), 1, 1)
    with pytest.raises(AssertionError):
        check_vectors(torch.zeros(1, 2), 1, 2)
