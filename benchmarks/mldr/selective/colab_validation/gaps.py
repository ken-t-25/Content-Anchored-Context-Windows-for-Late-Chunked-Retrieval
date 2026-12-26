"""Reconstruct the margin of the first two independent hits without labels."""
from common_gpu import load,base_vectors,write
import numpy as np
import torch

model,meta,tok,Q,info=load("gaps")
base=base_vectors(model,tok,list(tok),info)
rows={}
for (qid,_,seeds),q in zip(meta["rows"],Q,strict=True):
    assert len(seeds)==2
    a,b=(torch.stack([base[k] for k in seeds]) @ q).tolist()
    rows[qid]=[seeds,a,b]
gap=np.array([a-b for _,a,b in rows.values()])
info["min_gap"]=float(gap.min())
info["negative_gaps"]=int((gap<0).sum())
assert gap.min()>=-1e-4, info
n=meta["calibration"]
info["threshold"]=float(np.quantile(gap[:n],.25))
info["active"]=int((gap[n:]<=info["threshold"]).sum())
write("gaps",dict(info=info,rows=rows))
print({k:v for k,v in info.items() if k not in ("encoder","runtime")})
