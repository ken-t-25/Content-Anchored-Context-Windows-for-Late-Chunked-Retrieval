"""Shared GPU-only entry point for fixed MLDR train ranking experiments."""
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import torch
from latechunk.encoding import Encoder
from latechunk.group_encoding import encode_group_inputs, group_input
from latechunk.study_experiment import encoder_provenance, runtime_provenance

def load(mode):
    if not torch.cuda.is_available() or not __debug__:
        raise RuntimeError("Use CUDA with correctness checks enabled")
    meta = json.loads(Path("input.json").read_bytes())
    assert meta["mode"]==mode and meta["split"]=="train"
    enc = meta["encoder"]
    model = Encoder(enc["model"],device="cuda",model_revision=enc["model_revision"],
                    tokenizer_revision=enc["tokenizer_revision"],code_revision=enc["code_revision"])
    assert next(model.model.parameters()).is_cuda and encoder_provenance(model)==enc
    flat = np.fromfile("tokens.bin",dtype="<u2")
    tok,offset = {},0
    for c,n in zip(meta["ids"],meta["sizes"],strict=True):
        tok[c] = tuple(flat[offset:offset+n].tolist())
        offset+=n
    assert len(flat)==offset and len(tok)==len(meta["ids"])
    info = dict(runtime=runtime_provenance(model),encoder=enc,gpu=torch.cuda.get_device_name(),
                mode=mode,split="train",queries=len(meta["rows"]),unique_chunks=len(tok))
    print("GPU",info["gpu"],mode,info["queries"],len(tok),flush=True)
    t = perf_counter()
    qvec = model.encode_texts([q[1] for q in meta["rows"]],batch_size=32)
    assert torch.isfinite(qvec).all()
    info["query_s"]=perf_counter()-t
    return model,meta,tok,qvec,info

def base_vectors(model,tok,ids,info):
    start = perf_counter()
    matrix = {}
    for i in range(0,len(ids),2048):
        keys=ids[i:i+2048]
        units=[group_input(model.tokenizer,[tok[k]]) for k in keys]
        vectors=encode_group_inputs(model,units,16)
        matrix.update((k,v[0]) for k,v in zip(keys,vectors,strict=True))
        print("Independent",len(matrix),"/",len(ids),round(perf_counter()-start,2),"s",flush=True)
    assert len(matrix)==len(ids) and torch.isfinite(torch.stack(list(matrix.values()))).all()
    info["independent_s"]=perf_counter()-start
    return matrix

def write(name,record):
    with Path(name+".json").open("x",encoding="utf8") as f:
        json.dump(record,f,separators=(",",":"),allow_nan=False)
