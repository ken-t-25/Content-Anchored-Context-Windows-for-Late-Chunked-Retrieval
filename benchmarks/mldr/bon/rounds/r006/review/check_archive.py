"""Check the immutable predecessor and the public/private boundary before sign-off."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess
import sys

RD = Path(__file__).resolve().parents[1]
ROOT = RD.parents[4]
PUBLIC = RD/"review/evidence.csv"
LOCAL = RD/"runtime/inventory.csv"


def ensure(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(dest, paths):
    stream = io.StringIO()
    writer = csv.writer(stream,lineterminator="\n")
    writer.writerow(("file","bytes","sha256"))
    for f in paths:
        b = f.read_bytes()
        writer.writerow((f.relative_to(RD).as_posix(),len(b),sha256(b).hexdigest()))
    payload = stream.getvalue().encode()
    if dest.exists():
        ensure(dest.read_bytes()==payload, "Inventory changed")
    elif "--seal" in sys.argv:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(payload)


def run():
    prev = RD.parent/"r005"
    for p in ("review/evidence.csv","runtime/inventory.csv"):
        for row in csv.DictReader((prev/p).open(encoding="utf8")):
            ensure(sha256((prev/row["file"]).read_bytes()).hexdigest()==row["sha256"],"r005 changed")
    for name, sha in (("review/evidence.csv","8f4be0358ca2f403414101fc42c2a8ae61bb13cb97642e480348317875dd498e"),
                      ("runtime/inventory.csv","ca7d443e00341aa88956e866549db45ab05cd6df753f669988390b7758f5abb9")):
        ensure(sha256((prev/name).read_bytes()).hexdigest()==sha, "Changed r005 archive")
    visible, private = [], []
    for f in sorted(RD.rglob("*")):
        if f in (PUBLIC,LOCAL) or not f.is_file() or "__pycache__" in f.parts:
            continue
        ensure(not f.is_symlink() and f.resolve().is_relative_to(RD),"Unexpected link")
        rel = f.relative_to(RD)
        if rel.parts[0] in ("runtime","inputs") or rel.parts[:2]==("review","raw") or "artifacts" in rel.parts or f.suffix==".bin":
            private.append(f)
            continue
        ensure(f.suffix in (".csv",".json",".md",".py") and f.stat().st_size<500000,str(rel))
        content = f.read_text(encoding="utf-8-sig")
        ensure(not re.search(r"[a-zA-Z]:[\\/]Users[\\/]",content,re.I),"Machine path in "+str(rel))
        if f.suffix==".md":
            for url in re.findall(r"\]\(([^)]+)\)",content):
                if not url.startswith("http"):
                    target = (f.parent/url.split("#")[0]).resolve()
                    directory_link=target.is_relative_to(RD) and target.is_dir()
                    ensure(target==PUBLIC or target.is_file() or directory_link,"Missing reference "+url)
        visible.append(f)
    git = ["git","-c","core.fsmonitor=false","-C",str(ROOT)]
    names = [f.relative_to(ROOT).as_posix() for f in private+[LOCAL]]
    ignored = subprocess.check_output(git+["check-ignore","--stdin"],input=("\n".join(names)+"\n").encode())
    ensure(set(ignored.decode().splitlines())==set(names),"Unexpected private file visible to Git")
    tracked = subprocess.check_output(git+["ls-files","-co","--exclude-standard","--",RD.relative_to(ROOT).as_posix()])
    ensure(all(f.relative_to(ROOT).as_posix() in tracked.decode().splitlines() for f in visible),"Ignored public file")
    save(LOCAL,private)
    save(PUBLIC,visible)
    print("r005 intact. r006 files excluding inventories:",len(visible),"visible,",len(private),"private.")


if __name__=="__main__":
    run()
