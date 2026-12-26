"""Portable code only. The two fixed transfer exports are created on Colab."""
import json,zipfile
from validation_protocol import DIR,HERE,ROOT,sha

def pack():
    target=DIR/"frozen-transfer.zip"
    with zipfile.ZipFile(target,"x") as z:
        def put(k,v):
            if k.endswith(".py"):
                compile(v,k,"exec")
            z.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(DIR/"mldr-panel.zip") as base:
            for path in base.namelist():
                if path.endswith(".py"):
                    put(path,base.read(path))
        for n in ("validation_gpu.py","transfer_frozen.py"):
            put(n,(HERE/n).read_bytes())
        put("prepare_conteb.py",(ROOT/"scripts"/"prepare_conteb.py").read_bytes())
    record=dict(code_sha=sha(target.read_bytes()),primary_k=3,weights=[2,1],cap=1024,radius=1,training=False,
              datasets=["illuin-conteb/covid-qa","illuin-conteb/insurance"],
              models=["jinaai/jina-embeddings-v2-small-en","illuin-conteb/modernbert-large-insent"],
              strict="Common Jina panel limited to 8192 document tokens",
              insurance="If its sole source is excluded, report an additional window-only case with bounded individual model inputs.",
              inference="Within each dataset and encoder, pair by source using 10000 replicates and seed zero. No interval for a single source.")
    with (DIR/"frozen-transfer.json").open("x") as f:
        json.dump(record,f,indent=2)
    print(record["code_sha"],target.stat().st_size)

if __name__=="__main__":
    pack()
