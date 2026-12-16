"""Phase 3B/C. Frozen GPU evaluation on the previously examined MLDR test set."""
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.anchored import AnchoredGroup, AnchoredGroups, _plan, is_anchor
from latechunk.development_checkpoint import MeasuredForwards, tensor_digest
from latechunk.development_data import atomic_json, read_json, sha256_file
from latechunk.encoding import Encoder
from latechunk.group_encoding import group_input, encode_group_inputs
from latechunk.positional_refresh import PositionalRefresh
from latechunk.study_data import fingerprint, load_native, prepare_native
from latechunk.study_experiment import encoder_provenance, runtime_provenance, validate_phase, _rank, _metric_rows
from latechunk.study_refresh import encode_study_long_late
from scripts.calibrate_mldr_lengths import K, CAPS, boundaries, flags_for
from scripts.pilot_anchored import _as_document
from scripts.run_mldr_heldout import ATTENTION_CELLS, TEST_SOURCE, check_vectors, frozen_plan
from scripts.run_mldr_edits import AuditUpdates, POSITIONS, TRIALS, choose_sequences
from scripts.run_study_edits import _verify


def build_groups(encoder, doc_id, chunks, spec, original):
    if spec["kind"] == "anchored":
        return _plan(encoder, chunks, spec["cap"], K, "")
    flags = flags_for(doc_id, spec["kind"], spec.get("seed"), original, len(chunks))
    sizes = [len(c.token_ids) for c in chunks]
    ends = boundaries(sizes, flags, spec["cap"], spec.get("every"))
    rows = []
    prev = 0
    for end in ends:
        part = chunks[prev:end]
        unit = group_input(encoder.tokenizer, [c.token_ids for c in part])
        if len(unit.token_ids) > min(spec["cap"], encoder.max_length):
            raise ValueError("Unexpected oversized group on this evaluation split")
        rows.append(AnchoredGroup(tuple(c.chunk_id for c in part),unit))
        prev = end
    assert prev==len(chunks) and len({c.chunk_id for c in chunks})==len(chunks)
    return rows


class ControlGroups(AnchoredGroups):
    def __init__(self, encoder, doc, spec, original, batch):
        self.spec, self.doc, self.original = spec, doc.doc_id, original
        super().__init__(encoder, doc.chunks, token_cap=spec["cap"], anchor_k=K, batch_size=batch)

    def _groups(self, chunks, prefix):
        assert not prefix
        return build_groups(self._encoder, self.doc, chunks, self.spec, self.original)


def full_vectors(encoder, docs, spec, originals, batch):
    if spec["kind"] == "long_late":
        return encode_study_long_late(encoder, docs, token_cap=spec["cap"], overlap=spec["overlap"], batch_size=batch)
    groups = [g for d in docs for g in build_groups(encoder,d.doc_id,d.chunks,spec,originals[d.doc_id])]
    assert [k for g in groups for k in g.chunk_ids] == [c.chunk_id for d in docs for c in d.chunks]
    return torch.cat(encode_group_inputs(encoder,[g.input for g in groups],batch))


def quality(encoder, ds, specs, originals, batch, query_batch, meter, out, identity):
    meter.reset()
    start = perf_counter()
    queries = encoder.encode_texts([q.text for q in ds.queries],batch_size=query_batch)
    width = encoder.model.config.hidden_size
    check_vectors(queries, len(ds.queries),width)
    qhash = tensor_digest(queries)
    qpath = out/"queries.json"
    if not qpath.exists():
        atomic_json(qpath,dict(identity=identity,hash=qhash,seconds=perf_counter()-start,**meter.statistics))
    assert read_json(qpath)["hash"]==qhash and read_json(qpath)["identity"]==identity
    order = list(specs)
    random.Random(0).shuffle(order)
    for i,key in enumerate(order,1):
        dest = out/"quality"/(key+".json")
        spec = specs[key]
        if not dest.exists():
            meter.reset()
            start = perf_counter()
            x = full_vectors(encoder,ds.documents,spec,originals,batch)
            seconds = perf_counter()-start
            check_vectors(x,ds.coverage["eligible_chunks"],width)
            assert meter.statistics["max_padded_length"]<=spec["cap"]
            ranks = _rank(queries,x,ds,10)
            rows = _metric_rows(ranks,ds,10)
            atomic_json(dest,dict(identity=identity,key=key,spec=spec,query_hash=qhash,vector_hash=tensor_digest(x),
                                  chunks=len(x),seconds=seconds,rows=rows,**meter.statistics,
                                  **{m:mean(r[m] for r in rows.values()) for m in ("ndcg@10","recall@10")}))
        result = read_json(dest)
        assert (result["key"],result["identity"],result["query_hash"],result["spec"])==(key,identity,qhash,spec)
        print("QUALITY",i,key,round(result["ndcg@10"],6),round(result["recall@10"],5),flush=True)
    for cap in CAPS:
        a,b = [read_json(out/"quality"/f"{cap}_{k}.json") for k in ("anchored","replay")]
        assert a["vector_hash"]==b["vector_hash"] and a["rows"]==b["rows"]


def history(encoder, doc, snapshots, spec, originals, batch, meter, refs):
    original = originals[doc.doc_id]
    long = spec["kind"]=="long_late"
    if long:
        state = PositionalRefresh(encoder,window=spec["cap"],overlap=spec["overlap"],batch_size=batch,
                                  special_tokens="wrap",oversized_singleton=True)
        state.refresh(doc.chunked,tuple(c.chunk_id for c in doc.chunks))
    elif spec["kind"]=="anchored":
        state = AnchoredGroups(encoder,doc.chunks,token_cap=spec["cap"],anchor_k=K,batch_size=batch)
    else:
        state = ControlGroups(encoder,doc,spec,original,batch)
    meter_audit = AuditUpdates(meter)
    results = {}
    for operation,chunks in snapshots.items():
        ids = tuple(c.chunk_id for c in chunks)
        edited = _as_document(encoder.tokenizer,doc.doc_id,chunks)
        def change(s):
            return s.refresh(edited,ids) if long else s.refresh(chunks)
        stats = meter_audit(operation,spec["arm"],state,change)
        if chunks not in refs:
            current = replace(doc,chunks=chunks,chunked=edited)
            x = full_vectors(encoder,[current],spec,originals,batch)
            check_vectors(x,len(ids),encoder.model.config.hidden_size)
            refs[chunks] = dict(zip(ids,x,strict=True))
        row = _verify(operation,stats,ids,state.vectors,refs[chunks]) | meter_audit.rows[operation,spec["arm"]]
        if not long:
            row["ends"] = [len(g) for g in state.group_map]
        assert row["max_input"]<=spec["cap"]
        results[operation]=row
    return results


def edits(encoder, ds, specs, originals, batch, meter, out, identity, stop):
    sequences,excluded=choose_sequences(encoder,ds)
    assert not excluded and len(sequences)==len(ds.documents)
    total = 0
    for cap in CAPS:
        for number,doc in enumerate(ds.documents,1):
            if total>=stop:
                return
            dest=out/"edits"/str(cap)/f"{number:03}.json"
            if not dest.exists():
                seqs=sequences[doc.doc_id]
                record=dict(doc_id=doc.doc_id,identity=identity,target=cap,changes={},arms={})
                for pos,(replacement,inserted,snapshots) in seqs.items():
                    assert replacement.token_ids!=inserted.token_ids and len(replacement.token_ids)==len(inserted.token_ids)
                    record["changes"][pos]=dict(target=replacement.chunk_id,inserted=inserted.chunk_id,
                        replacement=replacement.text,hashes={op:fingerprint([(c.chunk_id,c.text,c.token_ids) for c in snap])
                                                           for op,snap in snapshots.items()})
                keys=[key for key,spec in specs.items() if spec["target"]==cap]
                random.Random(f"phase3/{doc.doc_id}/{cap}").shuffle(keys)
                for key in keys:
                    refs={}
                    record["arms"][key]={pos:history(encoder,doc,seqs[pos][2],specs[key],originals,batch,meter,refs)
                                        for pos in POSITIONS}
                    refs.clear()
                atomic_json(dest,record)
            record=read_json(dest)
            assert (record["identity"],record["doc_id"],record["target"])==(identity,doc.doc_id,cap)
            assert set(record["arms"])=={k for k,s in specs.items() if s["target"]==cap}
            total+=1
            if total%5==0 or total==1:
                print("EDIT_OK",total,cap,number,flush=True)
    assert total==300
    atomic_json(out/"complete.json",dict(identity=identity,verified=total,
                sha256={p.relative_to(out).as_posix():sha256_file(p) for p in sorted(out.rglob("*.json"))
                        if p.name!="complete.json"}))
    print("PHASE3_COMPLETE",total,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop",type=int,default=300,choices=range(301),metavar="0..300")
    args=parser.parse_args()
    if not torch.cuda.is_available() or not __debug__:
        raise RuntimeError("Requires CUDA and assertions")
    out=Path("phase3-output")
    if (out/"complete.json").exists():
        raise RuntimeError("Already complete")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    profiles,_=frozen_plan(Path("frozen"))
    baseline=read_json(Path("phase1-run.json"))
    plan=read_json(Path("phase3-frozen.json"))
    assert plan["train_fingerprints"]==profiles["overall"]["development_fingerprints"]
    assert plan["anchor_k"]==K and len(plan["variants"])==24
    assert read_json(Path("mldr-test.json"))["source"]==TEST_SOURCE
    cfg=profiles["overall"]["encoder_settings"]
    encoder=Encoder(cfg["model"],device="cuda",max_length=cfg["max_length"],
                    model_revision=cfg["model_revision"],tokenizer_revision=cfg["tokenizer_revision"])
    ds=prepare_native(encoder,load_native(Path("mldr-test.json")))
    assert encoder_provenance(encoder)==baseline["encoder"] and ds.fingerprints==baseline["fingerprints"]
    assert ds.coverage==baseline["coverage"] and len(ds.documents)==len(ds.queries)==100
    assert ds.coverage["eligible_chunks"]==1536 and encoder.model.dtype==torch.float32
    for name,frozen in profiles.items():
        assert sha256_file(Path(f"frozen/frozen-{name}.json"))==baseline["frozen_files"][name]
        validate_phase("held-out",ds,frozen,encoder)
    batch=profiles["overall"]["study_config"]["batch_size"]
    query_batch=profiles["overall"]["study_config"]["query_batch_size"]
    originals={d.doc_id:[is_anchor(c.text,K) for c in d.chunks] for d in ds.documents}
    run=dict(stage="exploratory-length-controls",gpu=torch.cuda.get_device_name(),encoder=baseline["encoder"],
             runtime=runtime_provenance(encoder),dtype=str(encoder.model.dtype),batch=batch,query_batch=query_batch,
             fingerprints=ds.fingerprints,coverage=ds.coverage,attention_limit=ATTENTION_CELLS,
             frozen_sha256=sha256_file(Path("phase3-frozen.json")),specs=plan["variants"],trials=TRIALS,
             sources={p.as_posix():sha256_file(p) for d in ("latechunk","scripts") for p in sorted(Path(d).glob("*.py"))})
    identity=fingerprint(run)
    print("PHASE3_GPU",run["gpu"],identity,flush=True)
    if not (out/"run.json").exists():
        atomic_json(out/"run.json",run)
    assert read_json(out/"run.json")==run
    meter=MeasuredForwards(encoder,ATTENTION_CELLS)
    meter.install()
    try:
        probe=encoder.tokenizer("Check the unpadded attention path.")["input_ids"]
        reference=meter.original([probe])[0]
        meter.use_zero_mask_fast_path()
        torch.testing.assert_close(meter([probe])[0],reference,atol=1e-6,rtol=1e-5)
        quality(encoder,ds,run["specs"],originals,batch,query_batch,meter,out,identity)
        print("PHASE3_RETRIEVAL_VERIFIED",flush=True)
        edits(encoder,ds,run["specs"],originals,batch,meter,out,identity,args.stop)
    finally:
        meter.close()


if __name__=="__main__":
    main()
