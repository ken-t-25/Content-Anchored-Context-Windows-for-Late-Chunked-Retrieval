"""Extract the immutable numerical snapshots from a Drive-saved Colab notebook."""
import base64,io,json,re,sys
from pathlib import Path
import numpy as np
from validation_protocol import DIR,HERE,sha,COUNT,BLOCK,RAD

def unpack(path,expected):
    raw=path.read_bytes()
    assert __debug__ and sha(raw)==expected
    nb=json.loads(raw)
    dest=DIR/"blocks"
    dest.mkdir(exist_ok=True)
    panel=json.loads((DIR/"protocol.json").read_bytes())["sha256"]
    script=sha((HERE/"validation_gpu.py").read_bytes())
    files=[]
    for c in nb["cells"]:
        for record in c.get("outputs",[]):
            html="".join(record.get("data",{}).get("text/html",[]))
            if not re.search(r'MLDR (?:block|extra|transfer) ',html):
                continue
            category,name,h=re.findall(r'MLDR (block|extra|transfer) ([a-z0-9_]+\.npz) SHA256 ([a-f0-9]{64})',html)[0]
            encoded,=re.findall("data:application/octet-stream;base64,([a-zA-Z0-9+/=]+)",html)
            b=base64.b64decode(encoded,validate=True)
            assert sha(b)==h
            with np.load(io.BytesIO(b),allow_pickle=False) as z:
                if category=="block":
                    r=json.loads(z["metadata"].item()) if name=="done.npz" else z
                    assert r["panel"]==panel and r["script"]==script
                elif category=="extra":
                    assert name in ("random.npz","cosine_latency.npz") or name in {f"edits{i:02d}.npz" for i in range(10,61,10)}
                    assert set(z.files)=={"data"} and json.loads(z["data"].item())
                else:
                    assert name.removeprefix("scores_") in {f"{t}_{d}.npz" for t in ("jina","insent") for d in ("covidqa","insurance")}
                    info=json.loads(z["data"].item())["info"]
                    assert info["settings"]==dict(k=3,cap=1024,weights=[2,1],radius=1)
                    assert info["source"]["repo"] in ("illuin-conteb/insurance","illuin-conteb/covid-qa")
                for key in z.files:
                    assert z[key].dtype.kind in 'iufU'
                    if z[key].dtype.kind=="f":
                        assert np.isfinite(z[key]).all()
            out={"block":dest,"extra":DIR/"controls","transfer":DIR/"transfer"}[category]/name
            out.parent.mkdir(exist_ok=True)
            if out.exists():
                assert sha(out.read_bytes())==h
            else:
                with out.open("xb") as f:
                    f.write(b)
            files.append(name)
    total=sum(len(np.load(p,allow_pickle=False)["qids"]) for p in dest.glob("main*.npz"))
    print("Saved blocks",len(files),"verified local",total,"/",COUNT,"queries",files[-3:],flush=True)
    if (dest/"done.npz").exists():
        required={f"main{i:04d}.npz" for i in range(0,COUNT,BLOCK)}|{f"wide{i:04d}.npz" for i in range(0,RAD,BLOCK)}|{"done.npz","timing.npz"}
        assert {p.name for p in dest.glob("*.npz")}==required and total==COUNT
        print("All 19 blocks accounted for")
    return files

if __name__=="__main__":
    unpack(Path(sys.argv[1]),sys.argv[2])
