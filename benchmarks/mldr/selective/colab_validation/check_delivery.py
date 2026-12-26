"""Verify the complete, paired evidence before making a compact review bundle."""
import ast,csv,hashlib,io,json,sys,zipfile
from pathlib import Path
import numpy as np
from validation_scores import DIR,DEST,HERE,COUNT,KS,save,sha
from unpack_validation import unpack

def table(name):
    with (DEST/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def check():
    m={r["method"]:r for r in table("metrics")}
    cases=table("per_query_ndcg")
    qids=[r["qid"] for r in cases]
    assert len(qids)==len(set(qids))==len(set(r["source"] for r in cases))==COUNT
    assert all(int(r["set_diff"])==0 for r in cases)
    assert len(m)==36 and len(table("secondary"))==25
    assert [r["qid"] for r in table("secondary_queries")]==qids
    for name,source,data in [("primary",m,cases),("exploratory",{r["method"]:r for r in table("secondary")},table("secondary_queries"))]:
        for method,summary in source.items():
            y=np.array([float(r[method]) for r in data])
            assert len(y)==COUNT and np.isfinite(y).all()
            assert np.all((y==0)|np.isclose(y[:,None],1/np.log2(1+np.arange(1,11)),rtol=0,atol=1e-10).any(1))
            assert abs(y.mean()-float(summary["ndcg10"]))<1e-12
            assert abs((y>0).mean()-float(summary["recall10"]))<1e-12
            assert abs((y==1).mean()-float(summary["hit1"]))<1e-12
            assert int(summary["rescued"])-int(summary["lost"])==round(float(summary["delta_recall"])*COUNT)
    assert len(table("per_query_cost"))==len(KS)*128 and len(table("cosine_requests"))==4*128
    assert len(table("workloads_all"))==150
    assert len(table("events"))==1620 and len(table("matched_inputs"))==985
    assert sum(r["rebuild_checked"]=="True" for r in table("events"))==162
    assert len(table("transfer_coverage"))==4 and len(table("transfer"))==28
    assert len(table("transfer_queries"))==2*(998+120)
    assert all(not r["lo"] and not r["hi"] for r in table("transfer") if r["dataset"]=="insurance")
    print("Checked primary and exploratory metric identities, edits, timings and transfer panels.")

def bundle(nb):
    assert nb.resolve().parent==DIR.resolve()
    raw=nb.read_bytes()
    assert nb.stem=="snapshot-"+sha(raw)[:15]
    recorded=unpack(nb,sha(raw))
    assert len(set(recorded))>=31
    doc=json.loads(raw)
    cells=[c for c in doc["cells"] if c["cell_type"]=="code"]
    for c in cells:
        assert c["execution_count"] is not None and not any(r["output_type"]=="error" for r in c["outputs"])
    basic=json.loads((DIR/"CSC2508-MLDR-7326.ipynb").read_bytes())
    # Include one clean copy of each worker in a standalone notebook. No user metadata or outputs.
    basic["cells"][0]["source"]=["# CSC2508 · MLDR train + external checks\n",
        "Select T4 and upload mldr-panel.zip, mldr-controls.zip and frozen-transfer.zip. Run in order. Use a fresh runtime. Global train panel only.\n"]
    assert "".join(basic["cells"][1]["source"]).strip()=="".join(cells[0]["source"]).strip()
    for cell in cells[1:]:
        source="".join(cell["source"])
        ast.parse(source)
        basic["cells"].append(dict(cell_type="code",metadata={},source=source.splitlines(True),outputs=[],execution_count=None))
    out=DIR/"reproduce.ipynb"
    clean=(json.dumps(basic,ensure_ascii=False,indent=1)+"\n").encode()
    if out.exists():
        assert out.read_bytes()==clean
    else:
        with out.open("xb") as f:f.write(clean)
    files=[p for p in DIR.rglob("*") if p.is_file() and
           (not p.name.startswith("snapshot-") or p==nb) and p.name not in {"checksums.csv","review.zip"}]
    files.extend(HERE.glob("*.py"))
    paths={p:p.relative_to(DIR).as_posix() if p.is_relative_to(DIR) else "scripts/"+p.name for p in files}
    info=[dict(path=paths[p],bytes=p.stat().st_size,sha256=sha(p.read_bytes())) for p in sorted(files)]
    save(DIR,"checksums.csv",info)
    paths[DIR/"checksums.csv"]="checksums.csv"
    target=DIR/"review.zip"
    if not target.exists():
        with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
            for p,r in paths.items():
                if p.suffix not in (".zip",".ipynb") or r=="reproduce.ipynb":
                    z.write(p,r)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert all(z.read(r)==p.read_bytes() for p,r in paths.items() if r in z.namelist())
        assert {"REPORT.md","RUN.md","checksums.csv","evaluation/transfer.csv","evaluation/metrics.csv"} <= set(z.namelist())
        print("Verified",len(z.namelist()),"files in",target.name, target.stat().st_size,sha(target.read_bytes()))

if __name__=="__main__":
    assert __debug__
    check()
    if len(sys.argv)==2:
        bundle(Path(sys.argv[1]).resolve())
