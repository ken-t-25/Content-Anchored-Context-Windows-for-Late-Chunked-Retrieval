"""Package only pre-tokenised train candidates. Does not load a model or transmit labels."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT / "results/research-integration/colab-selective-20261218"
DEV = OUT.parent / "mldr-development"
VAR = DEV / "colab-final-20261206/variants"
DIGEST = {
    "naive": "3c399a3e00b87232aa2bb106f18750f545525ec2079fad6e3b5744c7f7f04954",
    "local_contextual-cap1024": "80b6136305ac31c6f3f84a284a8e85ba03dbd5c9d906e6b8be087295bf3340d4",
    "content_anchored-cap4096-k8-prefix0": "5329d0069cd1c03b2fb9f06ee9cd7121f29765276bffdd946aedd372015cb56f",
}
CAL, N = 256, 1024
def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(path, expected):
    raw = path.read_bytes()
    assert sha(raw) == expected, path
    return json.loads(raw)

def archive():
    idx = read(DEV / "data-index.json", "56f2b83ada9545936df3211b4f6ee9be2eee11d24eb67a460c8ca90dab0a1b25")
    assert idx["split"] == idx["source"]["split"] == "train"
    docs = idx["documents"]
    loc = {c:(i,j) for i,d in enumerate(docs) for j,c in enumerate(d["chunk_ids"])}
    qs = sorted(idx["queries"], key=lambda q:sha(("gap-gate-v1/"+q["source_doc_id"]).encode()))
    assert len(qs) == len({q["source_doc_id"] for q in qs}) == len({q["query_id"] for q in qs}) == 8606
    assert len(loc) == sum(len(d["chunk_ids"]) for d in docs) == 219987
    return idx, loc, qs

def baseline(name, idx, loc, qs):
    data = read(VAR / name / "result.json", DIGEST[name])
    assert data["status"] == "complete" and data["chunks"] == len(loc)
    assert idx["fingerprints"] == data["fingerprints"]
    assert len(data["per_query"]) == len(qs)
    for q in qs:
        row = data["per_query"][q["query_id"]]
        target, = q["relevance"]
        assert q["relevance"][target] == 1
        assert idx["documents"][loc[target][0]]["doc_id"] == q["source_doc_id"] == row["source_doc_id"]
        assert len(set(row["ranking"])) == len(row["ranking"]) == 10 and all(k in loc for k in row["ranking"])
    return data

def around(c, loc, docs, r=1):
    i,j = loc[c]
    return docs[i]["chunk_ids"][max(0,j-r):j+r+1]

def pack(mode):
    assert mode in ("gaps","neighbors") and __debug__
    idx,loc,qs = archive()
    docs = idx["documents"]
    base = baseline("naive",idx,loc,qs)
    f = DEV / "document-tokens.npy"
    assert sha(f.read_bytes()) == idx["token_file_sha256"]
    tokens = np.load(f,mmap_mode="r",allow_pickle=False)
    rows, needed, centers = [],set(),set()
    for q in (qs if mode=="gaps" else qs[CAL:CAL+N]):
        key = q["query_id"]
        seeds = base["per_query"][key]["ranking"][:2 if mode=="gaps" else 10]
        rows.append([key,q["text"],seeds])
        if mode=="gaps":
            needed.update(seeds)
        else:
            for s in seeds:
                centers.update(around(s,loc,docs))
                needed.update(around(s,loc,docs,2))
    ids = sorted(needed,key=loc.get)
    pieces = []
    for c in ids:
        i,j = loc[c]
        d = docs[i]
        a,b = d["spans"][j]
        start = d["offset"]
        v = tokens[start+a:start+b]
        assert len(v)==b-a>0 and v.min()>=0 and v.max()<65536
        pieces.append(v)
    manifest = dict(split="train",encoder=base["encoder"],mode=mode,rows=rows,ids=ids,
                    sizes=list(map(len,pieces)),calibration=CAL,
                    neighborhoods={k:around(k,loc,docs) for k in ids if k in centers})
    out = OUT / (mode+"-input.zip")
    OUT.mkdir(parents=True,exist_ok=True)
    def store(z, name, raw):
        z.writestr(zipfile.ZipInfo(name),raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=4)
    with zipfile.ZipFile(out,"x") as z:
        store(z,"input.json",json.dumps(manifest,separators=(",",":")).encode())
        store(z,"tokens.bin",np.concatenate(pieces).astype("<u2").tobytes())
        for s in ["common_gpu.py",mode+".py"]:
            store(z,s,(HERE/s).read_bytes())
        for s in sorted((ROOT/"latechunk").glob("*.py")):
            if s.stem in ("__init__","anchored","chunking","data","dependency","directional","encoding",
                           "group_encoding","retrieval","selective","sticky","study_data","study_experiment","study_refresh"):
                store(z,"latechunk/"+s.name,s.read_bytes())
    print(out,len(rows),len(ids),len(centers),out.stat().st_size,sha(out.read_bytes()))

if __name__ == "__main__":
    pack(sys.argv[1])
