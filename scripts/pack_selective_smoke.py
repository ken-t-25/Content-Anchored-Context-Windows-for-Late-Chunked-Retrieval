"""Create a small GPU-only Colab bundle from the archived MLDR train export."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/research-integration"
SOURCES = ("__init__", "anchored", "chunking", "data", "dependency", "directional", "encoding",
           "group_encoding", "retrieval", "selective", "sticky", "study_data", "study_experiment",
           "study_refresh")


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected input {path}")
    return json.loads(raw)


def training_export(evaluation):
    index = checked(RESULTS / "mldr-development/data-index.json",
                    "56f2b83ada9545936df3211b4f6ee9be2eee11d24eb67a460c8ca90dab0a1b25")
    normalize = lambda s: " ".join(s.casefold().split())
    exclude = {doc["id"] for doc in evaluation["documents"]}
    ids = {q["id"] for q in evaluation["queries"]}
    texts = {normalize(q["text"]) for q in evaluation["queries"]}
    exclude.update(q["source_doc_id"] for q in index["queries"]
                   if q["query_id"] in ids or normalize(q["text"]) in texts)
    eligible = [doc["doc_id"] for doc in index["documents"] if doc["doc_id"] not in exclude
                and len(doc["chunk_ids"]) >= 3 and 1024 <= doc["wrapped_tokens"] <= 4096]
    sources = set(sorted(eligible, key=lambda d: hashlib.sha256(("selective-fit-v1/"+d).encode()).digest())[:128])
    fit = checked(RESULTS / "mldr-smoke/mldr-train-source.json",
                  "57f8c7e72976bf238029a0cecc7da209a43dc2b014da1fd929965b52cb2d8efc")
    fit["documents"] = [doc for doc in fit["documents"] if doc["id"] in sources]
    fit["queries"] = [q for q in fit["queries"] if q["source_doc_id"] in sources]
    if fit["split"] != "train" or len(fit["documents"]) != 128 or len(fit["queries"]) != 128:
        raise ValueError("Unexpected fit panel")
    return fit


LAUNCH = '''from pathlib import Path
from google.colab import files
import hashlib, io, os, subprocess, sys, tempfile, torch, zipfile
if not torch.cuda.is_available():
    raise RuntimeError("Connect a GPU runtime first. No CPU fallback.")
print("GPU", torch.cuda.get_device_name())
print("Choose the matching selective-input.zip")
upload = files.upload()
if len(upload) != 1:
    raise ValueError("Upload only the input ZIP")
raw = next(iter(upload.values()))
if hashlib.sha256(raw).hexdigest() != "INPUT_SHA256":
    raise ValueError("Wrong or incomplete ZIP")
work = Path(tempfile.mkdtemp(prefix="csc2508-selective-"))
print("Run directory", work)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    if z.testzip() is not None or not all((work/p).resolve().is_relative_to(work) for p in z.namelist()):
        raise ValueError("Invalid input")
    z.extractall(work)
env = dict(os.environ, USE_TF="0", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
           MKL_NUM_THREADS="2", HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.0",
                "huggingface-hub==0.35.3", "einops", "filelock"], env=env, check=True)
cmd = [sys.executable, "-u", "scripts/run_selective.py", "--native", "smoke-train.json",
       "--fit-native", "fit-train.json", "--out-dir", "results", "--check-edits"]
try:
    subprocess.run(cmd, env=env, cwd=work, check=True)
finally:
    saved = sorted((work/"results").glob("*.json"))
    if saved:
        status = "complete" if (work/"results/summary.json").exists() else "partial"
        dest = work / (work.name+"-"+status+".zip")
        with zipfile.ZipFile(dest, "x", compression=8) as z:
            for f in saved:
                z.write(f, f.name)
        print(status, dest.name, len(saved), hashlib.sha256(dest.read_bytes()).hexdigest())
        files.download(str(dest))
'''


def build(out):
    smoke = (RESULTS / "mldr-smoke/mldr-train-smoke.json").read_bytes()
    panel = json.loads(smoke)
    if panel["split"] != "train" or panel["source"]["split"] != "train":
        raise ValueError("Only MLDR training panels are allowed")
    fit = training_export(panel)
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / "selective-input.zip"
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in SOURCES:
            archive.write(ROOT / f"latechunk/{name}.py", f"latechunk/{name}.py")
        archive.write(ROOT / "scripts/run_selective.py", "scripts/run_selective.py")
        archive.writestr("smoke-train.json", smoke)
        archive.writestr("fit-train.json", json.dumps(fit, ensure_ascii=False))
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    cell = LAUNCH.replace("INPUT_SHA256", digest)
    compile(cell, "colab", "exec")
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {"cell_type": "markdown", "id": "intro", "metadata": {},
             "source": ["# CSC2508 · Selective context smoke test\n",
                        "Use a fresh T4 runtime. Run the cell and select `selective-input.zip`. ",
                        "This fits a boundary classifier on 128 MLDR train sources and checks both ideas ",
                        "on a separate small training panel. The final ZIP includes per-query rankings and edit checks."]},
            {"cell_type": "code", "id": "run", "execution_count": None, "outputs": [],
             "metadata": {}, "source": cell.splitlines(keepends=True)},
        ],
    }
    (out / "CSC2508-Selective.ipynb").write_text(json.dumps(notebook, indent=2, ensure_ascii=False), encoding="utf8")
    print(bundle, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    build(parser.parse_args().out_dir)
