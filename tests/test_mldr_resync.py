"""Regression tests for the independent edit workload and the matched controls."""
import pytest

from latechunk.anchored import AnchoredChunk, is_anchor
from latechunk.development_checkpoint import MeasuredForwards
from latechunk.study_data import fingerprint
from scripts.run_mldr_resync import ARMS, groups, run_one
from test_refresh_integrity import harness


def test_control_follows_retained_id_after_shift(harness):
    encoder,_ = harness
    encoder.max_length = 128
    old = tuple(AnchoredChunk(f"11_{i}", str(i), (i+1,)) for i in range(60))
    flags = {c.chunk_id:is_anchor(c.text,8) for c in old}
    shifted = (AnchoredChunk("11_new", "new", (22,)),)+old
    def layout(chunks, arm):
        return [g.chunk_ids for g in groups(encoder,"11",chunks,arm,flags)]
    assert layout(old,"anchored")==layout(old,"pinned")==layout(old,"replay")
    assert layout(old,"ordinal")==layout(old,"id_hash")
    assert layout(shifted,"ordinal")!=layout(shifted,"id_hash")
    for arm in ("anchored","pinned","id_hash"):
        assert layout(old,arm)[1:]==layout(shifted,arm)[-len(layout(old,arm)[1:]):]
    with pytest.raises(ValueError):
        layout(shifted,"other")


def test_all_caches_start_at_original_and_match_rebuild(harness):
    encoder,_ = harness
    encoder.max_length = 128
    def encode(text):
        return tuple(encoder.tokenizer(text,add_special_tokens=False)["input_ids"])
    chunks = [dict(id=f"42_{i}",text=t) for i,t in enumerate(["alpha","beta","gamma","delta","omega"])]
    donor = "w " * 24
    tokens = {c["id"]:encode(c["text"]) for c in chunks}
    doc = dict(id="42",chunks=chunks,tokens_sha=fingerprint(list(tokens.values())),trials={})
    tokens.update(d=encode(donor),donors={"d":donor})
    for i,pos in enumerate(("early","middle","late"),1):
        doc["trials"][pos] = dict(index=i,target=f"42_{i}",equal="new",equal_sha=fingerprint(encode("new")),
                                 donor="d",insert_id=f"42_new-{i}")
    meter = MeasuredForwards(encoder,1000)
    meter.install()
    try:
        result = run_one(encoder,meter,doc,tokens,encode,"fixture")
    finally:
        meter.close()
    assert set(result["arms"])==set(ARMS)
    for arm,rows in result["arms"].items():
        assert len(rows)==13 and rows["noop"]["encoder_calls"]==0
        for pos,t in doc["trials"].items():
            assert rows[pos+"/delete"]["removed_ids"]==[t["target"]]
            assert rows[pos+"/resize"]["removed_ids"]==[]
            assert t["insert_id"] in rows[pos+"/insert"]["changed_ids"]
            assert sum(rows[pos+"/insert"]["ends"])==6
            for op in ("insert","delete"):
                assert result["arms"]["pinned"][pos+"/"+op]["ends"]==result["arms"]["anchored"][pos+"/"+op]["ends"]
