from latechunk.development_selection import variant_grid
from latechunk.study_experiment import StudyConfig
from scripts.split_football import assign, deduplicate, drop_empty_chunks, player_key


def test_default_grid_is_unchanged_and_football_grid_has_the_same_shape():
    default = [row["variant_id"] for row in variant_grid()]
    assert len(default) == 27 and "content_anchored-cap4096-k8-prefix1" in default
    football = [row["variant_id"] for row in variant_grid((512, 1024, 2048))]
    assert len(football) == 27
    assert "long_late-cap512-overlap64" in football and not any("cap4096" in v for v in football)


def test_a_512_token_cap_validates():
    StudyConfig(context_cap=512, overlap=64).validate(8192, method="long_late")
    StudyConfig(context_cap=512).validate(8192, method="content_anchored")


def test_empty_chunks_are_dropped_unless_a_query_targets_one():
    docs = [{"id": "A", "chunks": [{"id": "A_0", "text": "x"}, {"id": "A_1", "text": " "}]}]
    cleaned, dropped = drop_empty_chunks(docs, [{"relevance": {"A_0": 1}}])
    assert dropped == ["A_1"] and [c["id"] for c in cleaned[0]["chunks"]] == ["A_0"]
    try:
        drop_empty_chunks(docs, [{"relevance": {"A_1": 1}}])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected a targeted empty chunk to fail")


def test_duplicates_keep_the_copy_with_more_queries_then_the_accented_id():
    assert player_key("KylianMbappé") == player_key("KylianMbappe") == "kylianmbappe"
    docs = [{"id": i} for i in ("KylianMbappe", "KylianMbappé", "RubenDias", "RúbenDias", "Solo")]
    queries = [{"source_doc_id": d} for d in ["KylianMbappe"] * 3 + ["KylianMbappé"] + ["RubenDias", "RúbenDias"]]
    kept, dropped = deduplicate(docs, queries)
    assert sorted(kept) == ["KylianMbappe", "RúbenDias", "Solo"]
    assert {d["dropped"] for d in dropped} == {"KylianMbappé", "RubenDias"}


def test_assignment_is_deterministic_and_balanced_within_length_bands():
    lengths = {f"d{i:02d}": 100 + i for i in range(50)}
    side, band = assign(lengths, 0.4, 5, 0)
    assert assign(lengths, 0.4, 5, 0) == (side, band)
    for b in range(5):
        members = [d for d in lengths if band[d] == b]
        assert len(members) == 10 and sum(side[d] == "development" for d in members) == 4
