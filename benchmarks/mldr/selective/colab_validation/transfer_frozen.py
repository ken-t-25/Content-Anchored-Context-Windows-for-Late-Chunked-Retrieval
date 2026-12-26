"""One preselected K=3 transfer rule. No MLDR files are read by this worker."""
import json, os, sys, subprocess, traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn.functional import normalize
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer, AutoModel
from latechunk.study_data import load_native,prepare_native,fingerprint
from latechunk.encoding import Encoder
from latechunk.group_encoding import GroupInput,encode_group_inputs
from latechunk.retrieval import ndcg_at_k,recall_at_k
from validation_gpu import rrf,window

DATASETS=("covid-qa","insurance")
JINA="jinaai/jina-embeddings-v2-small-en"
INSENT="illuin-conteb/modernbert-large-insent"
JREV="44e7d1d6caec8c883c2d4b207588504d519788d0"

def dataset(name):
    assert name in DATASETS
    p=Path(name+".json")
    if not p.is_file():
        subprocess.run([sys.executable,"-u","prepare_conteb.py","--repo","illuin-conteb/"+name,"--source-split","train",
                        "--dataset","conteb-"+name,"--split","test","--out",str(p)],check=True)
    src=json.loads(p.read_bytes())["source"]
    assert src["split"]=="train" and src["repo"]=="illuin-conteb/"+name
    return load_native(p),src

def transfer_encoder(tag,rev):
    if tag=="jina":
        enc=Encoder(JINA,device="cuda",model_revision=rev,tokenizer_revision=rev)
    else:
        tok=AutoTokenizer.from_pretrained(INSENT,revision=rev)
        pool=json.loads(Path(hf_hub_download(INSENT,"1_Pooling/config.json",revision=rev)).read_bytes())
        assert pool["pooling_mode_mean_tokens"] and not pool["pooling_mode_cls_token"]
        net=AutoModel.from_pretrained(INSENT,revision=rev,attn_implementation="eager",reference_compile=False,
                                      use_safetensors=True).to("cuda").eval()
        enc=Encoder.__new__(Encoder)
        enc.model,enc.tokenizer,enc.device,enc.max_length=net,tok,"cuda",8192
    assert next(enc.model.parameters()).is_cuda
    return enc

def doc_unit(tok,parts,index):
    """InSeNT average pooling, search_document prefix and explicit SEP boundaries."""
    prefix=len(tok("search_document:",add_special_tokens=True)["input_ids"])-1
    ids=tok("search_document: "+tok.sep_token.join(parts),truncation=False,verbose=False)["input_ids"]
    ends=[i for i,c in enumerate(ids) if c==tok.sep_token_id]
    assert len(ends)==len(parts) and ends[-1]==len(ids)-1
    a=prefix if index==0 else ends[index-1]+1
    assert a<ends[index]
    return GroupInput(tuple(ids),((a,ends[index]),)),0

def modern_window(c,near,text,tok):
    selected=[c]
    j=near.index(c)
    result=doc_unit(tok,[text[c]],0)
    for proposal in near[:j]+near[j+1:]:
        newer=sorted(selected+[proposal],key=near.index)
        u=doc_unit(tok,[text[x] for x in newer],newer.index(c))
        if len(u[0].token_ids)<=1024:
            selected=newer
            result=u
    return result

def encode(enc,units):
    vectors={}
    for a,b,bs in [(0,512,8),(512,1024,4),(1024,8192,1)]:
        keys=[k for k,(u,j) in units.items() if a<len(u.token_ids)<=b]
        for i in range(0,len(keys),1000):
            part=keys[i:i+1000]
            groups=[units[k][0] for k in part]
            out=encode_group_inputs(enc,groups,bs)
            for k,v in zip(part,out,strict=True):
                vectors[k]=v[units[k][1]]
    assert len(vectors)==len(units)
    return vectors

def run(name,tag,rev):
    assert torch.cuda.is_available() and __debug__
    enc=transfer_encoder(tag,rev)
    native,src=dataset(name)
    tok=enc.tokenizer
    # Common Jina source panel for both models. Insurance is also recorded separately if the
    # full-document cap rules out its only source. Never allow an oversized individual input.
    reference=tok if tag=="jina" else AutoTokenizer.from_pretrained(JINA,revision=JREV)
    standard=prepare_native(SimpleNamespace(tokenizer=reference,max_length=8192),native)
    ds=standard
    separate=False
    if not standard.queries and name=="insurance":
        ds=prepare_native(SimpleNamespace(tokenizer=reference,max_length=100000000),native)
        separate=True
    info=dict(dataset=name,source=src,model=JINA if tag=="jina" else INSENT,revision=rev,
              standard_coverage=standard.coverage,coverage=ds.coverage,case_only=separate,fp=ds.fingerprints,
              gpu=torch.cuda.get_device_name(),settings=dict(k=3,cap=1024,weights=[2,1],radius=1))
    print("TRANSFER READY",tag,name,len(ds.documents),len(ds.queries),separate,flush=True)
    if not ds.queries:
        return dict(info=info,queries=[])
    text,tokens,near={},{},{}
    for doc in ds.documents:
        ids=[c.chunk_id for c in doc.chunks]
        for j,c in enumerate(doc.chunks):
            text[c.chunk_id]=c.text
            tokens[c.chunk_id]=c.token_ids
            near[c.chunk_id]=ids[max(0,j-1):j+2]
    ids=list(text)
    order={c:j for j,c in enumerate(ids)}
    assert len(ids)>=10
    qtext=[("" if tag=="jina" else "search_query: ")+q.text for q in ds.queries]
    Q=enc.encode_texts(qtext,batch_size=8)
    if tag=="jina":
        raw={c:window(c,[c],tokens,tok,"raw") for c in ids}
        local={c:window(c,near[c],tokens,tok) for c in ids}
    else:
        raw={c:doc_unit(tok,[text[c]],0) for c in ids}
        local={c:modern_window(c,near[c],text,tok) for c in ids}
    assert all(len(x.token_ids)<=8192 for u in (raw,local) for x,j in u.values())
    info["oversize_solo"]=sum(len(x.token_ids)>1024 for x,j in local.values())
    info["context_windows"]=sum(len(local[c][0].token_ids)>len(raw[c][0].token_ids) for c in ids)
    print("TRANSFER ENCODE",len(ids),info["context_windows"],flush=True)
    a=encode(enc,raw)
    b=encode(enc,local)
    def scores(v):
        M=torch.stack([v[c] for c in ids])
        sim=Q@M.T
        assert torch.isfinite(sim).all()
        return sim,torch.argsort(sim,descending=True,stable=True)[:,:10].tolist()
    _,A=scores(a)
    sim,B=scores(b)
    records=[]
    for i,(q,sa,sb) in enumerate(zip(ds.queries,A,B,strict=True)):
        seed=[ids[j] for j in sa]
        candidates=sorted({k for s in seed[:3] for k in near[s]},key=order.get)
        ctx={c:float(sim[i,order[c]]) for c in candidates}
        full=[ids[j] for j in sb]
        top=rrf(seed,candidates,ctx)
        dual=rrf(seed,full,{c:float(sim[i,order[c]]) for c in full})
        ranks=dict(independent=seed,k3=top,local=full,dual_local=dual)
        assert all(len(set(r))==10 for r in ranks.values())
        records.append([q.query_id,q.source_doc_id,{order[c]:v for c,v in q.relevance.items()},
                        {k:[order[c] for c in v] for k,v in ranks.items()}])
    return dict(info=info,queries=records,chunk_ids=ids)

if __name__=="__main__":
    tag,name=sys.argv[1:3]
    assert tag in ("jina","insent") and name in DATASETS
    rev=JREV if tag=="jina" else HfApi().model_info(INSENT).sha
    result=run(name,tag,rev)
    path=Path(f"{tag}_{name.replace('-','')}.npz")
    with path.open("xb") as f:
        np.savez_compressed(f,data=json.dumps(result,separators=(",",":"),allow_nan=False))
    print("TRANSFER FILE",path,flush=True)
