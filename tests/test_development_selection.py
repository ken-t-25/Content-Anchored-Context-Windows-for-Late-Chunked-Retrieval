"""Regression tests for development-only variant selection and freezing."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from latechunk.development_selection import freeze_development, summarize_development, variant_grid
from latechunk.study_data import StudyDataset, StudyQuery, fingerprint
from latechunk.study_experiment import POLICIES, StudyConfig, encoder_provenance, read_frozen_config, resolve_policy_configs, write_new_json


SELECTED_ANCHORED = "content_anchored-cap4096-k8-prefix1"
BETTER_ANCHORED = "content_anchored-cap4096-k4-prefix0"
SELECTED_LONG = "long_late-cap2048-overlap512"
BETTER_LONG = "long_late-cap4096-overlap512"


@pytest.fixture
def study():
    encoder = SimpleNamespace(
        model_name="test-model", model_revision="model-sha", tokenizer_revision="tokenizer-sha",
        code_revision="model-code-sha", max_length=8192, tokenizer=SimpleNamespace(name_or_path="test-tokenizer"),
    )
    dataset = StudyDataset(
        "conteb-mldr", "train", "chunk", (object(),),
        (StudyQuery("train:1", "Development query", "A", {"A_1": 1}),),
        {"eligible_chunks": 20}, {"chunks": "chunks-sha", "queries": "queries-sha", "qrels": "qrels-sha"},
    )
    config = StudyConfig(batch_size=2)
    rows = [
        variant | {
            "status": "complete",
            "phase": "development",
            "base_study_config": asdict(config),
            "encoder": encoder_provenance(encoder),
            "coverage": dataset.coverage,
            "fingerprints": dataset.fingerprints,
            "ndcg@10": 0.7, "recall@10": 0.8, "encode_seconds": 10,
            "input_tokens": 700, "encoder_calls": 10, "encoding_groups": 20, "chunks": 20,
        }
        for variant in variant_grid()
    ]
    lookup = {row["variant_id"]: row for row in rows}
    lookup["naive"].update({"ndcg@10": 0.6, "input_tokens": 100, "encode_seconds": 7})
    lookup["naive_prefix"].update({"ndcg@10": 0.55, "input_tokens": 110, "encode_seconds": 8})
    lookup[SELECTED_ANCHORED].update({"ndcg@10": 0.86, "input_tokens": 300, "encode_seconds": 9})
    lookup[BETTER_ANCHORED].update({"ndcg@10": 0.862, "input_tokens": 450, "encode_seconds": 6})
    lookup[SELECTED_LONG].update({"ndcg@10": 0.829, "input_tokens": 400, "encode_seconds": 8})
    lookup[BETTER_LONG].update({"ndcg@10": 0.835, "input_tokens": 1000, "encode_seconds": 9})
    return rows, dataset, encoder, config


def test_grid_sweeps_distinct_methods_and_anchor_prefixes():
    grid = variant_grid()
    assert len(grid) == len({row["variant_id"] for row in grid}) == 27
    for cap in (1024, 2048, 4096):
        variants = [row for row in grid if row["config"].get("context_cap") == cap]
        assert {row["config"]["overlap"] for row in variants if row["policy"] == "long_late"} == {cap // 8, cap // 4}
        assert {(row["config"]["anchor_k"], row["config"]["anchor_prefix"]) for row in variants
                if row["policy"] == "content_anchored"} == {(4, False), (4, True), (8, False), (8, True)}


def test_selection_balances_quality_and_tokens_and_keeps_timing_frontier_separate(study):
    rows, _, _, _ = study
    result = summarize_development(rows)
    assert result["status"] == "complete"
    assert result["completed_variants"] == len(rows)
    overall = result["profiles"]["overall"]
    assert overall["selected"]["content_anchored"]["variant_id"] == SELECTED_ANCHORED
    assert overall["selected"]["long_late"]["variant_id"] == SELECTED_LONG
    assert overall["selected"]["content_anchored"]["ndcg_gap_from_best"] == pytest.approx(0.002)
    assert overall["pareto"]["input_tokens"] == ["naive", SELECTED_ANCHORED, BETTER_ANCHORED]
    assert overall["pareto"]["encode_seconds"] == [BETTER_ANCHORED]
    matched = result["profiles"]["4096"]["selected"]
    assert matched["long_late"]["variant_id"] == BETTER_LONG
    assert set(matched) == set(POLICIES)
    assert matched["naive_prefix"]["variant_id"] == "naive_prefix"
    assert summarize_development(reversed(rows)) == result


def test_pending_failed_and_missing_variants_cannot_be_frozen(study):
    rows, data, encoder, config = study
    failed = rows[1] | {"status": "failed", "error": "interrupted encoding"}
    summary = summarize_development([rows[0], failed])
    assert summary["status"] == "incomplete"
    assert summary["completed_variants"] == 1
    assert len(summary["unfinished"]) == 26
    assert summary["unfinished"][0]["error"] == "interrupted encoding"
    assert summary["unfinished"][1]["status"] == "missing"
    with pytest.raises(ValueError, match="before all planned development variants"):
        freeze_development(summary, dataset=data, encoder_settings={}, encoder=encoder, base_config=config)


def test_summary_detects_incompatible_measurements(study):
    rows, _, _, _ = study
    for patch, error in [
        ({"fingerprints": {"qrels": "different"}}, "Mismatched study coverage"),
        ({"base_study_config": {"batch_size": 1}}, "Mismatched common study configuration"),
        ({"chunks": 21}, "did not index the shared eligible chunks"),
        ({"input_tokens": 0}, "positive standalone input_tokens"),
        ({"phase": "held-out"}, "not a development measurement"),
    ]:
        with pytest.raises(ValueError, match=error):
            summarize_development([rows[0], rows[1] | patch])
    with pytest.raises(ValueError, match="configuration does not match"):
        summarize_development([rows[3] | {"config": {"context_cap": 2048}}])


def test_summary_retains_paired_source_document_interval(study):
    rows, _, _, _ = study
    for row in rows:
        if row["variant_id"] in {SELECTED_ANCHORED, SELECTED_LONG}:
            score = row["ndcg@10"]
            row["per_query"] = {f"q{i}": {"source_doc_id": f"d{i//2}", "ndcg@10": score, "recall@10": 1.0}
                                for i in range(4)}
    result = summarize_development(rows)
    paired = result["profiles"]["overall"]["content_anchored_vs_long_late"]["metrics"]["ndcg@10"]
    assert paired["sources"] == 2
    assert paired["estimate"] == pytest.approx(0.031)
    assert paired["interval_95"] == pytest.approx([0.031, 0.031])


def test_frozen_file_reloads_independently_tuned_policy_settings(study, tmp_path):
    rows, data, encoder, config = study
    summary = summarize_development(rows)
    payload = freeze_development(summary, dataset=data, encoder_settings={}, encoder=encoder, base_config=config)
    path = tmp_path / "mldr.frozen.json"
    write_new_json(path, payload)
    loaded = read_frozen_config(path)
    resolved = resolve_policy_configs(StudyConfig(**loaded["study_config"]), loaded["policy_configs"])
    assert (resolved["long_late"].context_cap, resolved["long_late"].overlap) == (2048, 512)
    anchor = resolved["content_anchored"]
    assert (anchor.context_cap, anchor.anchor_k, anchor.anchor_prefix) == (4096, 8, True)
    assert loaded["encoder_settings"]["model_revision"] == encoder.model_revision
    assert loaded["encoder_settings"]["tokenizer_revision"] == encoder.tokenizer_revision
    assert loaded["development_query_text_hashes"] == [fingerprint("Development query")]
    assert loaded["development_selection"]["comparison_summary_sha256"] == fingerprint(summary)
    with pytest.raises(ValueError, match="common study configuration"):
        freeze_development(summary, dataset=data, encoder_settings={}, encoder=encoder,
                           base_config=replace(config, batch_size=1))
