"""Inventory round evidence without publishing private paths, content or weights."""
import csv
import hashlib
import io
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
RD = HERE.parent
ROOT = RD.parents[4]
BIN = RD/"runtime"
INVENTORY = HERE/"evidence.csv"
PRIVATE = BIN/"inventory.csv"


def table(files):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["relative_path","bytes","sha256"])
    for p in files:
        content = p.read_bytes()
        w.writerow([p.relative_to(RD).as_posix(),len(content),hashlib.sha256(content).hexdigest()])
    return out.getvalue().encode()


def save(path, data):
    if path.exists():
        if path.read_bytes()!=data:
            raise RuntimeError("Inventory changed: "+path.name)
    else:
        with path.open("xb") as f:
            f.write(data)


def run():
    public, private = [], []
    for f in sorted(RD.rglob("*")):
        if f in (PRIVATE,INVENTORY) or not f.is_file() or "__pycache__" in f.parts:
            continue
        if f.is_symlink() or not f.resolve().is_relative_to(RD):
            raise RuntimeError("Unexpected link")
        p = f.relative_to(RD)
        if (p.parts[0] in ("inputs","runtime") or p.parts[:2]==("review","raw")
                or "artifacts" in p.parts or f.suffix==".bin"):
            private.append(f)
        else:
            if f.suffix not in (".json",".csv",".md",".py"):
                raise RuntimeError("Unexpected public file: "+str(p))
            if f.stat().st_size > 500000 or b":" b"/users/" in f.read_bytes().lower().replace(b"\\", b"/"):
                raise RuntimeError("Review file for private data: "+str(p))
            public.append(f)
    root = ["git","-c","core.fsmonitor=false","-C",str(ROOT)]
    names = [f.relative_to(ROOT).as_posix() for f in private + [PRIVATE]]
    found = subprocess.check_output([*root,"check-ignore","--stdin"],input=("\n".join(names)+"\n").encode())
    if set(found.decode().splitlines()) != set(names):
        raise ValueError("Some private artifacts are git-visible")
    outputs = [f.relative_to(ROOT).as_posix() for f in public + [INVENTORY]]
    if not set(outputs).issubset(set(subprocess.check_output(
            [*root,"ls-files","-co","--exclude-standard","--",RD.relative_to(ROOT).as_posix()]
            ).decode().splitlines()) | {INVENTORY.relative_to(ROOT).as_posix()}):
        raise ValueError("A reproducibility file is ignored")
    save(PRIVATE, table(private))
    save(INVENTORY, table(public))
    print(len(public),"public,",len(private),"private. Two inventory files excluded.")


if __name__ == "__main__":
    run()
