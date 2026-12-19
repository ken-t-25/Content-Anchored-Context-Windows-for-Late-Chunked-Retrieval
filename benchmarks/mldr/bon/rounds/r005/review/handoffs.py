"""Reconcile submitted files and the isolated exploration inputs before closeout."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

from recheck import RD,HERE,bon,CODES,digest,read,require,emit


def screen_history():
    art=bon.seat(RD,"A2")/"artifacts"
    def rows(folder):
        with gzip.open(art/folder/"rankings.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                yield json.loads(line)
    n=0
    for result,old,next_ in zip(rows(""),rows("screen"),rows("screen2"),strict=True):
        for r,alias in ((old,"both"),(next_,"selective")):
            require(r["qid"]==result["qid"],"A2 trial identity")
            mapping={"final":alias,"local_excess":"final"}
            for key,rank in r["ranks"].items():
                require(result["ranks"][mapping.get(key,key)]==rank,"A2 ranking change")
        n+=1
    require(n==4396,"A2 historical coverage")
    print(n,"A2 original screen series verified")


def check_tree(code):
    receipt=read(RD/"runtime"/(code+".json"))
    tree=Path(receipt["worktree"])
    git=["git","-c","core.fsmonitor=false","-C",str(tree)]
    def output(*args):
        return subprocess.check_output(git+list(args)).decode().strip()
    require(output("branch","--show-current")=="codex/bon-"+RD.name+"-"+code and
            output("rev-parse","HEAD")==receipt["base"],"Wrong worker base")
    require(not output("diff","--name-only") and not output("diff","--cached","--name-only"),
            "Changed tracked files")
    base=RD.parents[1].relative_to(bon.ROOT)
    allowed={Path(n) for n in ("AGENTS.md","BEST_OF_N.md")}
    allowed.update(base/n for n in (".gitignore","bon.py","evaluate.py","panel.py","split-v1.json"))
    folder=RD.relative_to(bon.ROOT)
    allowed.update(folder/n for n in ("DOD.md","RETURN_TEMPLATE.md","ROUND.md","plan.json","rules.json"))
    seat=folder/"agents"/code
    allowed.add(seat/"AGENTS.md")
    files=read(RD/"runtime"/(code+"-received.json"))
    visible={Path(n) for n in output("ls-files","--others","--exclude-standard").splitlines()}
    require(visible<=allowed|{seat/f for f in files},"Unexpected worker files")
    for rel in allowed:
        expected=receipt["dod"] if rel.name=="DOD.md" else digest((bon.ROOT/rel).read_bytes())
        require(digest((tree/rel).read_bytes())==expected,"Changed worker instruction or evaluator "+rel.name)
    for rel,sha in files.items():
        require(digest((tree/seat/rel).read_bytes())==sha==digest((bon.ROOT/seat/rel).read_bytes()),
                "Changed handoff "+code+" "+rel)
    private=tree/base/"private"
    require({p.name for p in private.iterdir()}=={"worker.json","explore.jsonl.gz"} and
            read(private/"worker.json")=={k:receipt[k] for k in ("round","agent","base")} and
            digest((private/"explore.jsonl.gz").read_bytes())==digest((bon.ROOT/base/"private/explore.jsonl.gz").read_bytes()),
            "Worker binding or input mismatch")
    return dict(seat=code,branch=output("branch","--show-current"),base=receipt["base"],
                received=len(files),visible=len(visible),role_sha256=digest((tree/seat/"AGENTS.md").read_bytes()),
                inputs="explore",tracked_differences=0)


if __name__=="__main__":
    bon.main_only()
    bon.check_rules(RD)
    screen_history()
    logs=[check_tree(a) for a in (sys.argv[1:] or CODES)]
    if not sys.argv[1:]:
        emit(HERE/"worktrees.csv",logs)
    print("Worker handoffs verified",[(r["seat"],r["received"]) for r in logs])
