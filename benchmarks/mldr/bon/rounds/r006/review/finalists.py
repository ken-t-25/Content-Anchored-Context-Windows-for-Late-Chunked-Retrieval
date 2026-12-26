"""Pin the three original submissions and verify the cross-round validation replay."""
import gzip
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RD = HERE.parent
sys.path.insert(0, str(RD.parents[1]))
import bon
from panel import LOCK, digest, pretty, require, write_once


def read(path):
    return json.loads(path.read_bytes())


def historical():
    bon.main_only()
    bon.check_rules(RD)
    plan = bon.plan_of(RD)
    require(plan["round"] == RD.name == "r006", "Wrong terminal round")
    require(set(plan["sources"]) == set(plan["roles"]) == {"A3","A4","A6"}, "Unexpected candidate")
    require(digest((RD.parent/"r005/review/evidence.csv").read_bytes()) ==
            plan["previous_inventory"]["public"], "Wrong predecessor")
    return plan


def no_prior_use():
    for d in bon.ROUNDS.glob("r[0-9][0-9][0-9]"):
        require(not any((d/"review").glob("confirmation*")) and
                not (d/"review/raw/confirmation").exists(), "Prior confirmation record")


def origins(copy=False):
    plan = historical()
    if copy:
        no_prior_use()
    summary = {}
    for code,spec in plan["sources"].items():
        orig = bon.folder(spec["round"])
        bon.check_rules(orig)
        expected = {k:spec[k] for k in ("report","submission")}
        slate = read(orig/"review/validation-slate.json")
        require(slate["plan"] == digest((orig/"plan.json").read_bytes()) and
                slate["rules"] == bon.rules() and slate["entries"][code] ==
                bon.slate_entry(orig,code) == expected, "Historical slate mismatch")
        before = bon.seat(orig,code)
        after = bon.seat(RD,code)
        files = [before/"RETURN.md"] + sorted(p for p in (before/"submission").rglob("*")
                                             if p.is_file() and "__pycache__" not in p.parts)
        # Keep the literal relative links in the original A6 return functional locally.
        if code=="A6":
            files.extend(before/"artifacts"/name for name in (
                "ledger.json","rankings.jsonl.gz","diagnostics.json",
                "final/metrics.json","final/per_query.jsonl.gz"))
        hashes = {}
        for src in files:
            rel = src.relative_to(before)
            dest = after/rel
            require(src.resolve().is_relative_to(before.resolve()) and
                    dest.resolve().is_relative_to(after.resolve()),"Path outside seat")
            data = src.read_bytes()
            if copy:
                write_once(dest,data)
            require(data == dest.read_bytes(), "Changed candidate file")
            hashes[rel.as_posix()] = digest(data)
        require(bon.slate_entry(RD,code)==expected, "Wrong copy")
        prior = read(orig/"review/validation.json")[code]
        require(prior["submission"]==expected["submission"] and prior["split"]==digest(LOCK.read_bytes()),
                "Wrong historical validation")
        summary[code] = dict(**spec,files=hashes,original_predictions=prior["per_query_sha256"],
                             slate_sha256=digest((orig/"review/validation-slate.json").read_bytes()))
    payload = pretty(summary)
    if copy:
        write_once(HERE/"origins.json",payload)
    require((HERE/"origins.json").read_bytes()==payload,"Changed source identity")
    return summary


def tests():
    for code in origins():
        target = bon.seat(RD,code)/"submission"
        result = subprocess.run([sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",
                                 "--tb=short",str(target.relative_to(bon.ROOT))],cwd=bon.ROOT,
                                stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        print(code,result.stdout.decode("utf8",errors="replace").strip(),flush=True)
        result.check_returncode()
        log = HERE/"raw/tests"/(code+".log")
        if not log.exists():
            write_once(log,result.stdout)
    origins()


def verify_slate(stage):
    plan = historical()
    slate = read(HERE/(stage+"-slate.json"))
    require(slate["plan"]==digest((RD/"plan.json").read_bytes()) and slate["round"]==RD.name and
            slate["stage"]==stage and slate["rules"]==bon.rules() and
            slate["entries"]=={a:bon.slate_entry(RD,a) for a in plan["sources"]},"Slate drift")
    return slate


def validation():
    specs=origins()
    verify_slate("validation")
    results=read(HERE/"validation.json")
    for code,spec in specs.items():
        log = (HERE/"raw/tests"/(code+".log")).read_text(encoding="utf8")
        require(" passed" in log and " failed" not in log, "Test missing")
        prev = bon.folder(spec["round"])/"review"
        require(results[code] == read(prev/"validation.json")[code],"Validation metrics changed")
        expected = spec["original_predictions"]
        for root in (prev,HERE):
            path = root/"raw/validation"/code/"per_query.jsonl.gz"
            require(digest(gzip.decompress(path.read_bytes()))==expected,"Prior prediction drift")
        print(code,"validation identical",expected,flush=True)


if __name__=="__main__":
    op,=sys.argv[1:]
    if op=="stage":
        for a,s in origins(True).items():
            print(a,s["round"],s["submission"],flush=True)
    elif op=="tests":
        tests()
    elif op=="verify":
        validation()
    else:
        raise ValueError("Choose stage, tests or verify")
