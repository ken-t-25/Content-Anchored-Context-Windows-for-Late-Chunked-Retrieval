"""CUDA-only MLDR train diagnostic. Each edit starts from an unmodified cache."""
import argparse
import random
import sys
from copy import copy
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latechunk.anchored import AnchoredChunk, AnchoredGroups, _plan, is_anchor
from latechunk.development_checkpoint import MeasuredForwards, tensor_digest
from latechunk.development_data import read_json, atomic_json, sha256_file
from latechunk.encoding import Encoder
from latechunk.group_encoding import encode_group_inputs
from latechunk.study_data import fingerprint
from latechunk.study_experiment import encoder_provenance, runtime_provenance
from scripts.run_mldr_edits import AuditUpdates
from scripts.run_mldr_heldout import ATTENTION_CELLS, check_vectors
from scripts.run_mldr_lengths import build_groups
from scripts.run_study_edits import _verify

SOURCE = "fef56a05e64d02f2ac5451f9a8d553c67b8791d430485b00920096c13e6ecf16"
ARMS = ("anchored","replay","pinned","ordinal","id_hash")
CAP, K, BATCH = 4096, 8, 16


def groups(enc, doc, chunks, arm, original):
    if arm == "anchored":
        return _plan(enc, chunks, CAP, K, "")
    if arm == "replay":
        flags = list(original.values())
    elif arm == "pinned":
        flags = [original[c.chunk_id] if c.chunk_id in original else is_anchor(c.text,K) for c in chunks]
    elif arm in ("ordinal","id_hash"):
        # On the original MLDR snapshots, the stable suffix equals the zero-based ordinal.
        # Keep that suffix on retained chunks. A new chunk has an independent, non-numeric key.
        keys = range(len(chunks)) if arm == "ordinal" else [c.chunk_id.split("_",1)[1] for c in chunks]
        flags = [is_anchor(f"phase3/0/{doc}/{key}",K) for key in keys]
    else:
        raise ValueError(arm)
    return build_groups(enc, doc, chunks, dict(cap=CAP, kind="replay"), flags)


class Control(AnchoredGroups):
    def __init__(self, enc, doc, chunks, arm, original):
        self.doc, self.arm, self.original = doc, arm, original
        super().__init__(enc, chunks, token_cap=CAP, anchor_k=K, batch_size=BATCH)

    def _groups(self, chunks, prefix):
        assert not prefix
        return groups(self._encoder,self.doc,chunks,self.arm,self.original)


def prepare_work(doc, contents, encode):
    orig = tuple(AnchoredChunk(c["id"],c["text"],contents[c["id"]]) for c in doc["chunks"])
    assert fingerprint([c.token_ids for c in orig]) == doc["tokens_sha"]
    assert [c.chunk_id for c in orig] == [f"{doc['id']}_{n}" for n in range(len(orig))]
    edits = {"noop":orig}
    for pos,v in doc["trials"].items():
        i,uid = v["index"],v["target"]
        assert 0<i<len(orig)-1 and orig[i].chunk_id == uid
        equal = AnchoredChunk(uid, v["equal"], encode(v["equal"]))
        assert fingerprint(equal.token_ids) == v["equal_sha"]
        assert len(equal.token_ids)==len(orig[i].token_ids) and equal.token_ids!=orig[i].token_ids
        text,ids = contents["donors"][v["donor"]],contents[v["donor"]]
        assert abs(len(ids)-len(equal.token_ids))>=20 and all(c.token_ids!=ids for c in orig)
        edits[pos+"/equal"] = orig[:i]+(equal,)+orig[i+1:]
        edits[pos+"/resize"] = orig[:i]+(AnchoredChunk(uid,text,ids),)+orig[i+1:]
        edits[pos+"/insert"] = orig[:i+1]+(AnchoredChunk(v["insert_id"],text,ids),)+orig[i+1:]
        edits[pos+"/delete"] = orig[:i]+orig[i+1:]
    assert len(edits)==13 and max(sum(len(c.token_ids) for c in s) for s in edits.values())+2 <=8192
    return orig,edits


def run_one(enc, meter, doc, contents, encode, identity):
    did = doc["id"]
    orig, edits = prepare_work(doc,contents,encode)
    flags = {c.chunk_id:is_anchor(c.text,K) for c in orig}
    order = list(ARMS)
    random.Random("resync/0/"+did).shuffle(order)
    result = dict(doc_id=did,identity=identity,arms={},initial={})
    for arm in order:
        initial = (AnchoredGroups(enc,orig,token_cap=CAP,anchor_k=K,batch_size=BATCH)
                   if arm=="anchored" else Control(enc,did,orig,arm,flags))
        result["initial"][arm] = tensor_digest(torch.stack([initial.vectors[c.chunk_id] for c in orig]))
        audit = AuditUpdates(meter)
        rows = {}
        for name, chunks in edits.items():
            state = copy(initial)
            ids = tuple(c.chunk_id for c in chunks)
            stats = audit(name,arm,state,lambda s:s.refresh(chunks))
            layout = groups(enc,did,chunks,arm,flags)
            assert tuple(k for g in layout for k in g.chunk_ids)==ids
            assert tuple(g.chunk_ids for g in layout)==tuple(tuple(g) for g in state.group_map)
            assert max(len(g.input.token_ids) for g in layout) <= CAP
            matrix = torch.cat(encode_group_inputs(enc,[g.input for g in layout],BATCH))
            check_vectors(matrix,len(ids),enc.model.config.hidden_size)
            row = _verify(name,stats,ids,state.vectors,dict(zip(ids,matrix,strict=True))) | audit.rows[name,arm]
            row["ends"] = [len(g.chunk_ids) for g in layout]
            rows[name] = row
        result["arms"][arm] = rows
        del initial,state
    for pair in (("anchored","replay","pinned"),("ordinal","id_hash")):
        assert len({result["initial"][a] for a in pair})==1
    return result


def main(stop):
    if not torch.cuda.is_available() or not __debug__:
        raise RuntimeError("CUDA with assertions required")
    src = Path("train60.json")
    assert sha256_file(src)==SOURCE
    x = read_json(src)
    assert x["source"]["split"]=="train" and len(x["documents"])==60
    assert (x["primary"],x["k"],x["batch"])==(CAP,K,BATCH)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    cfg = dict(x["settings"])
    model = cfg.pop("model")
    enc = Encoder(model,device="cuda",**cfg)
    encinfo = encoder_provenance(enc)
    assert encinfo["tokenizer_sha256"] == x["identity"]["tokenizer_sha256"]
    assert enc.model.dtype == torch.float32 and encinfo["model_revision"] == cfg["model_revision"]
    run = dict(source=SOURCE, encoder=encinfo, gpu=torch.cuda.get_device_name(),runtime=runtime_provenance(enc),
               arms=ARMS,cap=CAP,k=K,batch=BATCH,limit=ATTENTION_CELLS,trials=2,
               code={p.as_posix():sha256_file(p) for d in ("latechunk","scripts") for p in sorted(Path(d).glob("*.py"))})
    identity = fingerprint(run)
    out = Path("p4-results")
    if (out/"complete.json").exists():
        raise RuntimeError("Run already complete")
    if not (out/"run.json").is_file():
        atomic_json(out/"run.json",run)
    assert fingerprint(read_json(out/"run.json"))==identity
    print("P4_CUDA",run["gpu"],identity,flush=True)
    def encode(text):
        return tuple(enc.tokenizer(text,add_special_tokens=False,truncation=False)["input_ids"])
    raw = {c["id"]:c["text"] for doc in x["documents"] for c in doc["chunks"]}
    contents = {k:encode(v) for k,v in raw.items()}
    contents["donors"] = raw
    meter = MeasuredForwards(enc,ATTENTION_CELLS)
    meter.install()
    try:
        probe = enc.tokenizer("Check unpadded attention.")["input_ids"]
        reference = meter.original([probe])[0]
        meter.use_zero_mask_fast_path()
        torch.testing.assert_close(meter([probe])[0],reference,rtol=1e-5,atol=1e-6)
        hashes = {}
        for i,doc in enumerate(x["documents"][:stop],1):
            p = out/"documents"/f"{i:03}.json"
            if not p.exists():
                atomic_json(p,run_one(enc,meter,doc,contents,encode,identity))
            data = read_json(p)
            assert data["identity"] == identity and data["doc_id"]==doc["id"] and set(data["arms"])==set(ARMS)
            hashes[p.name] = sha256_file(p)
            print("P4_OK",i,doc["id"],flush=True)
        if stop==60:
            atomic_json(out/"complete.json",dict(identity=identity,files=hashes))
            print("P4_DONE",len(hashes),flush=True)
    finally:
        meter.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stop",type=int,default=60,choices=range(1,61))
    main(parser.parse_args().stop)
