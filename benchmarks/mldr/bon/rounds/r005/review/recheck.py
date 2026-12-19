"""Main only. Run tests and reproduce the audited submissions without changing their files."""
import contextlib
import gzip
import io
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RD = HERE.parent
PREV = RD.parent/"r004"
sys.path.insert(0, str(RD.parents[1]))
sys.path.insert(0, str(RD.parent/"r001"/"review"))
import bon
from panel import digest, require, pretty, write_once, LOCK
from audit_replays import read, emit, read_lines, metrics, check, summarize

CODES = tuple(bon.plan_of(RD)["roles"])


def previous():
    """Validate pinned source code and rules without opening prior evaluation rows."""
    spec = read(PREV/"review/validation-slate.json")
    require(bon.rules()==spec["rules"]==read(RD/"rules.json"),"Common rules changed")
    roles = ("A3","A4","A5","A6")
    for a in roles:
        require(bon.slate_entry(PREV,a)==spec["entries"][a],"Prior entry changed")
    write_once(HERE/"previous.json",pretty(dict(round=PREV.name, split=digest(LOCK.read_bytes()),
              entries={a:spec["entries"][a] for a in roles},
              slate=digest((PREV/"review/validation-slate.json").read_bytes()))))


def verify(code):
    seat = bon.seat(RD,code)
    hashes = read(RD/"runtime"/(code+"-received.json"))
    for f, sha in hashes.items():
        require(digest((seat/f).read_bytes())==sha,"Changed file "+code+" "+f)
    saved, independent = [seat/"artifacts"/trial for trial in ("final","main-check")]
    identity = bon.slate_entry(RD, code)
    record = read(saved/"metrics.json")
    require(record["submission"]==identity["submission"] and record["stage"]=="explore" and record["n_queries"]==record["n_sources"]==4396
            and record["split"]==digest(LOCK.read_bytes()),"Wrong submission")
    require(read(independent/"metrics.json")==record, "Different metrics")
    for trial in (saved,independent):
        require(digest(gzip.decompress((trial/"per_query.jsonl.gz").read_bytes()))==
                record["per_query_sha256"], "Ranking, request or identity mismatch")
    tests = (HERE/"raw/tests"/(code+".log")).read_text(encoding="utf-8")
    require(" passed" in tests and " failed" not in tests, "Test result missing")
    ledger = read(seat/"artifacts/ledger.json")
    rows = []
    for trial in ledger:
        category = trial["kind"]
        require(category in ("primary","control","variant","oof"), "Invalid kind")
        path = (seat/trial["evidence"]).resolve()
        require(path.is_relative_to(seat.resolve()) and path.is_file() and path.stat().st_size>0, "Invalid evidence path")
        values = {k:float(trial[k]) for k in ("ndcg10","recall10","hit1","tokens")}
        require(all(math.isfinite(x) and x>=0 for x in values.values()), "Invalid trial values")
        if category=="primary":
            require(trial["name"]=="final", "Expected final")
            require(all(abs(v-record["metrics"]["candidate"][k])<1e-10 for k,v in values.items()),
                    "Incorrect primary metrics")
        rows.append(dict(seat=code,name=trial["name"],kind=category,**values,
                         evidence=path.relative_to(RD).as_posix()))
    require(sum(r["kind"]=="primary" for r in rows)==1 and sum(r["kind"] in ("primary","variant") for r in rows)<=(1 if code=="A6" else 8),
            "Check primary or budget")
    require(len(set(r["name"] for r in rows))==len(rows),"Duplicate trial name")
    return rows,dict(seat=code,**identity,n_files=len(hashes),trials=len(rows),
                     settings=sum(r["kind"] in ("primary","variant") for r in rows),
                     test_result=tests.strip().splitlines()[-1],replay=record["per_query_sha256"])


def replay(a):
    seat = bon.seat(RD,a)
    sub = seat/"submission"
    result = subprocess.run([sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",
        "--tb=short",str(sub.relative_to(bon.ROOT))],cwd=bon.ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(a,result.stdout.decode("utf8",errors="replace").strip(),flush=True)
    result.check_returncode()
    log = HERE/"raw/tests"/(a+".log")
    if not log.exists():
        write_once(log,result.stdout)
    if not (seat/"artifacts/main-check/metrics.json").exists():
        with contextlib.redirect_stdout(io.StringIO()):
            bon.trial(RD,a,"main-check")
    print("Verified",a,verify(a)[1],flush=True)


def audit():
    rows, receipts = [], []
    for a in CODES:
        trials, receipt = verify(a)
        rows.extend(trials)
        receipts.append(receipt)
    emit(HERE/"trials.csv",rows)
    write_once(HERE/"receipts.json",pretty(receipts))
    print(len(rows),"rows with",sum(r["settings"] for r in receipts),"candidate settings")


if __name__=="__main__":
    bon.main_only()
    bon.check_rules(RD)
    previous()
    if sys.argv[1:] == ["audit"]:
        audit()
    else:
        for a in sys.argv[1:]:
            replay(a)
