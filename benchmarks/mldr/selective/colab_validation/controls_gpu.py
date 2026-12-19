"""Matched nonadjacent passages and warm refresh timings on the validation T4."""
from dataclasses import asdict,replace
from pathlib import Path
import io,json
from time import perf_counter
import numpy as np
import torch
from common_gpu import load
from validation_gpu import window
from latechunk.anchored import AnchoredChunk,AnchoredGroups
from latechunk.study_refresh import StatelessRefresh
from latechunk.group_encoding import encode_group_inputs

def main():
    enc,meta,tok,Q,info=load("controls")
    near=meta["neighborhoods"]
    work={}
    for k,ids in near.items():
        work[k]=window(k,ids,tok,enc.tokenizer,"local")
    byid={}
    for start in range(0,len(work),2048):
        keys=list(work)[start:start+2048]
        vecs=encode_group_inputs(enc,[work[k][0] for k in keys],12)
        for c,v in zip(keys,vecs,strict=True):
            byid[c]=v[work[c][1]].clone()
        print("Matched controls",len(byid),"/",len(work),flush=True)
    scores={}
    for (qid,_,ids),q in zip(meta["rows"],Q,strict=True):
        vals=(torch.stack([byid[x] for x in ids])@q).tolist()
        assert np.isfinite(vals).all()
        scores[qid]=[ids,vals,sum(len(work[x][0].token_ids) for x in ids)]
    record("random",dict(info=info,scores=scores))
    chunk={k:AnchoredChunk(k,text,tok[k]) for k,text in meta["texts"].items()}
    def new(method,chunks):
        if method=="anchor":
            return AnchoredGroups(enc,chunks,token_cap=4096,anchor_k=8,batch_size=4)
        state=StatelessRefresh(enc,method=method,token_cap=1024,batch_size=4)
        state.refresh(chunks)
        return state
    def check_equal(state,fresh):
        assert set(state.vectors)==set(fresh.vectors)
        left=torch.stack(list(state.vectors.values()))
        right=torch.stack([fresh.vectors[k] for k in state.vectors])
        torch.testing.assert_close(left,right,atol=1e-6,rtol=1e-5)
    methods=["naive","local_contextual","anchor"]
    events=[]
    for i,(doc,ids,history) in enumerate(meta["edits"]):
        original=[chunk[c] for c in ids]
        sequence=methods[i%3:]+methods[:i%3]
        for m in sequence:
            if i==0:
                warm=new(m,original)
                del warm
            torch.cuda.synchronize()
            start=perf_counter()
            state=new(m,original)
            torch.cuda.synchronize()
            build=(perf_counter()-start)*1000
            for label,(pos,rep,ins) in zip(("early","middle","late"),history,strict=True):
                noop=state.refresh(original)
                assert noop.encoder_calls==noop.rewritten_vectors==noop.removed_vectors==0
                replaced=original.copy()
                replaced[pos]=replace(chunk[rep],chunk_id=ids[pos])
                inserted=replaced.copy()
                inserted.insert(pos+1,replace(chunk[ins],chunk_id=ids[pos]+"/insert"))
                for action,snapshot in (("replace",replaced),("insert",inserted),("delete",replaced)):
                    torch.cuda.synchronize()
                    start=perf_counter()
                    result=state.refresh(snapshot)
                    torch.cuda.synchronize()
                    ms=(perf_counter()-start)*1000
                    assert len(state.vectors)==len(snapshot)
                    checked=i%10==0
                    if checked:
                        check_equal(state,new(m,snapshot))
                    events.append([doc,m,label,action,len(ids),build,ms,result.refreshed_input_tokens,
                                   result.rewritten_vectors,result.removed_vectors,result.encoder_calls,checked,
                                   len(chunk[rep].token_ids)-len(original[pos].token_ids)])
                state.refresh(original)
            del state
        if (i+1)%10==0:
            print("Refresh",i+1,"sources",len(events),"records",flush=True)
            record("edits%02d"%(i+1),events)
            events=[]
    print("CONTROLS COMPLETE",flush=True)

def record(name,data):
    path=Path(name+".npz")
    with path.open("xb") as f:
        np.savez_compressed(f,data=json.dumps(data,separators=(",",":"),allow_nan=False))
    print("ARTIFACT",path.name,flush=True)

if __name__=="__main__":
    main()
