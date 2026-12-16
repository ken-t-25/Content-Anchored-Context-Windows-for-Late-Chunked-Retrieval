"""Small deterministic checks of the new controls. No pretrained models."""
import pytest
import torch

from latechunk.anchored import AnchoredChunk
from latechunk.development_checkpoint import MeasuredForwards
from latechunk.study_data import StudyDocument
from scripts.calibrate_mldr_lengths import boundaries, flags_for, layout, ll_grid, stats
from scripts.pilot_anchored import _snapshots, _as_document
from scripts.run_mldr_lengths import build_groups, history, full_vectors
from test_refresh_integrity import harness


def test_fixed_and_positional():
    assert boundaries([2,1,2,1,1],[False]*5,10,2)==[2,4,5]
    assert boundaries([3,3,1],[False]*3,6,3)==[1,3]
    # Hitting the cap before the fixed count starts a fresh count.
    assert boundaries([4,3,1,1,1],[False]*5,7,3)==[1,4,5]
    assert flags_for("a","ordinal",0,[],30)==flags_for("a","ordinal",0,[],31)[:-1]
    assert flags_for("a","replay",0,[True,False,True],4)==[True,False,True,False]
    with pytest.raises(ValueError):
        boundaries([0],[False],9)


def test_window_cost_grid_with_overlap_and_singletons():
    sizes=[[4,5,1,6,10,2],[8,1,3],[3,3,3,1,4],[9]]
    for item in ll_grid(sizes,8,24):
        spec={"kind":"long_late",**item}
        observed=stats([(str(i),s,[]) for i,s in enumerate(sizes)],spec)
        for k in ("mean","target_context"):
            assert observed[k]==pytest.approx(item[k])
    assert list(layout([2,4,2],[],dict(kind="long_late",cap=8,overlap=1)))==[(8,2,6),(5,2,2)]


def test_replay_freezes_ordinals_on_anchor_loss_and_insertion():
    from scripts.calibrate_mldr_lengths import coin
    original = [False, True, False, False, False]
    assert boundaries([1]*5, flags_for("d","replay",0,original,5),16)==[2,5]
    assert boundaries([1]*5, [False]*5,16)==[5]
    # An insertion before the unchanged anchor changes its index only in the content-based arm.
    assert boundaries([1]*6,flags_for("d","replay",0,original,6),16)==[2,6]
    assert boundaries([1]*6,[False]+original,16)==[3,6]
    from latechunk.anchored import is_anchor
    assert all(coin(str(i))==is_anchor(str(i),8) for i in range(80))


def test_phase3_same_initial_layout_and_rebuild(harness):
    encoder,_=harness
    chunks=tuple(AnchoredChunk(str(i),s,tuple(encoder.tokenizer(s,add_special_tokens=False)["input_ids"]))
                 for i,s in enumerate(["hello data","beta","gamma","omega","world","ok","omega","two"]))
    doc=StudyDocument("ex","",chunks,_as_document(encoder.tokenizer,"ex",chunks))
    from scripts.calibrate_mldr_lengths import coin
    originals={"ex":[coin(c.text) for c in chunks]}
    seq=_snapshots(encoder.tokenizer,chunks,0)
    meter=MeasuredForwards(encoder,max_attention_cells=80)
    meter.install()
    try:
        specs=[dict(kind=kind,cap=8,arm=kind,overlap=1,every=3 if kind=="fixed" else None,seed=1)
               for kind in ("anchored","replay","fixed","ordinal","long_late")]
        first,second=[full_vectors(encoder,[doc],spec,originals,16) for spec in specs[:2]]
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        for spec in specs:
            if spec["kind"]!="long_late":
                groups=build_groups(encoder,doc.doc_id,chunks,spec,originals["ex"])
                assert [k for g in groups for k in g.chunk_ids]==[c.chunk_id for c in chunks]
            result=history(encoder,doc,seq[2],spec,originals,16,meter,{})
            assert result["delete"]["removed_ids"]==[seq[1].chunk_id]
            assert result["noop_before"]["encoder_calls"]==result["noop_after"]["encoder_calls"]==0
            assert all(v["max_rebuild_error"]<1e-6 for v in result.values())
    finally:
        meter.close()
