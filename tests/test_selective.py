"""Model-free checks, including both experimental paths through native ranking."""
from dataclasses import replace
import json
from math import log2, sqrt

import pytest
import torch

from latechunk.anchored import AnchoredChunk
from latechunk.dependency import BoundaryRule, DependencyGroups, features, fit_weights, plan_dependency
from latechunk.directional import DirectionalIndex, directional_gain
from latechunk.selective import Settings, check_split, evaluate, training_pairs
from latechunk.study_data import NativeDataset, NativeDocument, StudyQuery, prepare_native
from scripts.run_selective import main


class Tokenizer:
    name_or_path = "fixture"

    def build_inputs_with_special_tokens(self, ids):
        return [101, *ids, 102]

    def __call__(self, text, *, add_special_tokens, **kwargs):
        ids = [int(w) for w in text.split()]
        return {"input_ids": self.build_inputs_with_special_tokens(ids) if add_special_tokens else ids}


class Fixture:
    max_length = 16
    device = "cpu"
    tokenizer = Tokenizer()
    model_revision = "one"

    def __init__(self):
        self.batches = []

    def encode_texts(self, texts, batch_size):
        return torch.tensor([[1., 0.]] * len(texts))

    def token_embeddings(self, batch):
        self.batches.append(tuple(batch))
        for tokens in batch:
            raw = tokens[1:-1]
            scores = {(1, 2): (.75, .95), (2, 3): (.9, .8)}.get(
                raw, tuple({1: .7, 2: .2, 3: .6}.get(x, .1) for x in raw))
            # Special vectors must not enter either pooled span.
            yield torch.tensor([[-100., 0.], *[[s, sqrt(1-s*s)] for s in scores], [-100., 0.]])


Q = torch.tensor([1., 0.])


def chunk(i, *tokens):
    return AnchoredChunk(str(i), " ".join(map(str, tokens)), tokens)


def dataset(label):
    docs = tuple(NativeDocument(f"{label}{d}", "", tuple(
        (f"{label}{d}_{i}", str(i)) for i in (1, 2, 3))) for d in (1, 2))
    queries = tuple(StudyQuery(d.doc_id, str(x), d.doc_id, {d.chunks[g][0]: 1})
                    for d, x, g in zip(docs, ([1, 2] if label=="a" else [3, 4]), [0, 1]))
    return prepare_native(Fixture(), NativeDataset("conteb-mldr", "train", docs, queries, label))


def test_gain_removes_common_improvement_and_ignores_donor_loss():
    assert directional_gain(.1, .1) == 0
    assert directional_gain(-.2, .3) == .3
    assert directional_gain(-.2, -.1) == 0
    assert directional_gain(.1, .3) == pytest.approx(.2)


def test_relative_reranking_deduplicates_both_donors_and_shares_pool():
    enc = Fixture()
    index = DirectionalIndex(enc)
    index.refresh({"x": [chunk("a",1),chunk("b",2),chunk("c",3)], "y": [chunk("other",4)]})
    r = index.rank(Q, k=2)
    assert r.seeds == ["a","c"] == r.rankings["naive"]
    assert r.candidates == ["a","b","c"]
    assert r.work.requested == 2 and r.work.encoder_calls == 1
    assert enc.batches[-1] == ((101,1,2,102), (101,2,3,102))
    assert r.rankings["directional"] == ["b","a"]
    assert r.scores["directional"]["b"] == pytest.approx(.9)
    assert r.scores["positive_gain"]["b"] == pytest.approx(.95)
    assert r.scores["neighbor_score"]["b"] == pytest.approx(.45)
    assert all(list(v) == r.candidates for v in r.scores.values())
    assert index.rank(Q, k=3).work.cache_hits == 2
    assert index.rank(Q, k=2, weight=0).rankings["directional"] == r.seeds
    # New scores must use the new query even on a cache hit.
    assert index.rank(-Q, k=4).work.encoder_calls == 0
    assert index.rank(-Q, k=4).scores["naive"]["a"] == pytest.approx(-.7)


def test_single_hop_respects_document_order_and_does_not_cross_sources():
    index = DirectionalIndex(Fixture())
    index.refresh({"x": [chunk("a",4),chunk("b",2),chunk("c",1)], "y": [chunk("d",3)]})
    assert index.rank(Q,k=1).candidates == ["b","c"]
    assert index.encoder.batches[-1] == ((101,2,1,102),)
    assert index.rank(Q,k=3).work.requested == 2
    assert index.rank(Q,k=4).work.requested == 2


def test_exact_layout_and_lru_eviction():
    # Same input sequence, two different span layouts, one forward row.
    index = DirectionalIndex(Fixture(),cache_size=1)
    snapshot = {"x": [chunk("a",1),chunk("b",2,3)], "y": [chunk("c",1,2),chunk("d",3)]}
    index.refresh(snapshot)
    r = index.rank(Q)
    assert r.work.input_tokens == 5 and r.work.new_layouts == 2
    assert r.scores["joint"]["a"] != r.scores["joint"]["c"]
    assert index.cached_pairs == 1
    assert index.rank(Q).work.new_layouts == 1
    assert index.rank(Q).rankings == r.rankings


def test_incremental_confirmation_edit_insert_delete_reorder_and_encoder_revision():
    enc = Fixture()
    idx = DirectionalIndex(enc)
    a,b,c = chunk("a",1),chunk("b",2),chunk("c",3)
    for snapshot in ([a,b,c], [a,b,chunk("c",4)], [a,b,chunk("x",4),c], [a,b,c], [c,b,a]):
        idx.refresh({"doc":snapshot})
        fresh = DirectionalIndex(enc)
        fresh.refresh({"doc":snapshot})
        assert idx.ids == fresh.ids
        torch.testing.assert_close(idx.matrix, fresh.matrix)
        assert idx.rank(Q).scores == fresh.rank(Q).scores
        noop = idx.refresh({"doc":snapshot})
        assert noop.encoder_calls == noop.rewritten_vectors == noop.removed_vectors == 0
        assert idx.rank(Q).work.encoder_calls == 0
    enc.model_revision = "two"
    with pytest.raises(RuntimeError):
        idx.rank(Q)
    assert idx.refresh({"doc":[c,b,a]}).rewritten_vectors == 3
    assert idx.rank(Q).work.new_layouts == 2
    assert idx.refresh({}).removed_vectors == 3
    with pytest.raises(ValueError):
        idx.rank(Q)


def test_limits_duplicate_keys_and_stable_ties():
    idx = DirectionalIndex(Fixture(),pair_cap=3)
    a,b=chunk("z",1),chunk("a",1)
    with pytest.raises(ValueError):
        idx.refresh({"x":[a],"y":[a]})
    assert idx.refresh({"x":[a,b]}).refreshed_groups == 1
    r = idx.rank(Q, k=1)
    assert r.work.over_cap == 1 and r.work.encoder_calls == 0
    assert r.rankings["directional"] == ["z"]
    with pytest.raises(ValueError):
        idx.rank(Q, weight=float("nan"))
    with pytest.raises(ValueError):
        idx.refresh({"x":[chunk("bad", *range(15))]})


def test_dependency_rule_direction_and_extremes():
    rule = BoundaryRule()
    donor = "Ada Lovelace was a writer."
    assert features(donor, "She wrote this.", True) != features("She wrote this.", donor, False)
    assert rule.probability(donor,"She wrote this.") < rule.probability(donor,"New Section")
    assert not BoundaryRule(p_min=0,p_max=0).cut("a","b")
    assert BoundaryRule(p_min=1,p_max=1).cut("a","b")
    assert rule.cut(donor,"this") == replace(rule).cut(donor,"this")
    with pytest.raises(ValueError):
        BoundaryRule(p_min=.7,p_max=.3)
    with pytest.raises(ValueError):
        fit_weights([(rule.weights,1)],device="cpu")


def test_dependency_cap_specials_oversized_singleton_and_stable_ids():
    enc = Fixture()
    chunks = [chunk("a",1),chunk("b",2,3),chunk("c",1,2,3,4),chunk("d",1)]
    def plan(p):
        return plan_dependency(enc,chunks,token_cap=5,rule=BoundaryRule(p_min=p,p_max=p))
    assert [g.chunk_ids for g in plan(0)] == [("a","b"),("c",),("d",)]
    assert [g.input.spans for g in plan(0)] == [((1,2),(2,4)),((1,5),),((1,2),)]
    assert len(plan(1)) == 4
    with pytest.raises(ValueError):
        plan_dependency(enc,[chunk(0,*range(15))],token_cap=5,rule=BoundaryRule())


def test_dependency_incremental_matches_rebuild_regardless_of_history_and_ids():
    enc = Fixture()
    chunks = [chunk(i, i) for i in range(1,9)]
    kw = dict(rule=BoundaryRule(p_min=.1,p_max=.6),token_cap=6)
    inc = DependencyGroups(enc, chunks, **kw)
    for doc in [chunks[1:], chunks+[chunk(9,2)], chunks[:1]+[chunk(2,3)]+chunks[2:], chunks]:
        inc.refresh(doc)
        fresh = DependencyGroups(enc,doc,**kw)
        assert fresh.group_map == inc.group_map
        for k in fresh.vectors:
            torch.testing.assert_close(fresh.vectors[k],inc.vectors[k])
        noop = inc.refresh(doc)
        assert noop.encoder_calls == noop.rewritten_vectors == noop.removed_vectors == 0
    renamed = [replace(c,chunk_id="new"+c.chunk_id) for c in chunks]
    assert inc.refresh(renamed).encoder_calls == 0
    assert inc.group_map == tuple(tuple("new"+k for k in group) for group in fresh.group_map)


def test_two_disjoint_native_panels_end_to_end():
    ev, fit = dataset("a"),dataset("b")
    cfg = Settings(cap=6,batch_size=2)
    assert len(list(training_pairs(fit, Fixture(), cfg.cap))) == 3
    saved = {}
    result = evaluate(Fixture(), ev, cfg, fit=fit, save=saved.__setitem__, check_edits=True)
    assert result["status"] == "complete" and result["fit"]["positive"] == 2
    assert saved["learner"]["rule"]["weights"] != cfg.rule.weights
    assert result["coverage"]["eligible_chunks"] == 6
    assert result["candidate_hit_rate"] == 1.0
    # The first query loses rank and the second gains rank. Do not assume a win.
    ranks = saved["rerank"]["methods"]["directional"]
    assert ranks["a1"]["ranking"][:3] == ["a1_2", "a2_2", "a1_1"]
    assert result["methods"]["directional"]["ndcg@10"] == pytest.approx((.5 + 1/log2(3)) / 2)
    assert result["edit_checks"] == "verified" and len(saved["edits"]["events"]) == 5
    assert saved["dependency_learned"]["layout"]["chunks"] == 6
    with pytest.raises(ValueError,match="overlap"):
        check_split(ev,ev)
    with pytest.raises(ValueError,match="overlap"):
        check_split(ev,replace(fit,queries=(replace(fit.queries[0],text="  1 "),)))
    with pytest.raises(ValueError,match="train"):
        evaluate(Fixture(),replace(ev,split="test"),cfg)


def test_gpu_only_and_output_guard(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    command=["--native","never-read.json","--out-dir"]
    with pytest.raises(RuntimeError,match="CUDA"):
        main(command+[str(tmp_path/"new")])
    with pytest.raises(FileExistsError):
        main(command+[str(tmp_path)])


def test_no_labels_at_search_or_group_planning():
    dataset_a = dataset("a")
    relabeled = replace(dataset_a, queries=tuple(
        replace(q, relevance={q.source_doc_id + "_3": 1}) for q in dataset_a.queries))
    saved = []
    for data in (dataset_a, relabeled):
        rows = {}
        evaluate(Fixture(), data, Settings(cap=6), save=rows.__setitem__)
        saved.append(rows)
    for name in ("directional", "positive_gain", "neighbor_score", "joint", "naive"):
        assert [r["ranking"] for r in saved[0]["rerank"]["methods"][name].values()] == [
            r["ranking"] for r in saved[1]["rerank"]["methods"][name].values()]
    assert saved[0]["dependency_rule"]["layout"] == saved[1]["dependency_rule"]["layout"]


def test_smoke_cli_serializes_both_ideas_with_fixture_encoder(tmp_path, monkeypatch):
    from scripts import run_selective

    for panel in ("a", "b"):
        source = dataset(panel)
        payload = {
            "dataset": source.dataset, "split": "train", "source": {"split": "train"},
            "documents": [{"id": d.doc_id, "chunks": [
                {"id": c.chunk_id, "text": c.text} for c in d.chunks]} for d in source.documents],
            "queries": [{"id": q.query_id, "source_doc_id": q.source_doc_id,
                         "text": q.text, "relevance": q.relevance} for q in source.queries],
        }
        (tmp_path / panel).write_text(json.dumps(payload), encoding="utf8")
    out = tmp_path / "new"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run_selective, "Encoder", lambda *args, **kwargs: Fixture())
    main(["--native", str(tmp_path / "a"), "--fit-native", str(tmp_path / "b"),
          "--cap", "6", "--out-dir", str(out), "--check-edits"])
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["edit_checks"] == "verified"
    assert len(summary["methods"]) == 10
    assert (out / "rerank.json").is_file() and (out / "dependency_learned.json").is_file()
