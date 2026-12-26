"""Round setup, worktree handoff and Main-only evaluation. Never promotes a candidate."""
import argparse
import json
import re
from pathlib import Path

from panel import HERE, ROOT, LOCK, PRIVATE, digest, pretty, require, write_once

ROUNDS = HERE/"rounds"
TEMPLATES = HERE/"templates"


def fingerprint(folder):
    require(folder.is_dir() and not folder.is_symlink(), f"Missing or linked {folder}")
    items = {}
    for f in sorted(folder.rglob("*")):
        require(not f.is_symlink() and f.resolve().is_relative_to(folder.resolve()), "Linked file")
        if f.is_file() and "__pycache__" not in f.parts:
            items[f.relative_to(folder).as_posix()] = digest(f.read_bytes())
    return digest(pretty(items))


def rules():
    files = [LOCK, HERE/"evaluate.py", HERE/"panel.py", HERE/"bon.py", ROOT/"latechunk/retrieval.py"]
    return {f.name:digest(f.read_bytes().replace(b"\r\n", b"\n")) for f in files}


def worker():
    f = PRIVATE/"worker.json"
    if f.is_file():
        return json.loads(f.read_bytes())
    require(not (HERE/"ASSIGNMENT.md").exists(), "Incomplete worker binding")
    return None


def main_only():
    require(worker() is None, "This operation belongs to Main")


def folder(rid):
    require(re.fullmatch(r"r[0-9]{3}", rid), "Round must have the form r001")
    return ROUNDS/rid


def plan_of(rd):
    return json.loads((rd/"plan.json").read_bytes())


def seat(rd, code):
    require(re.fullmatch(r"A[1-9][0-9]*", code) and code in plan_of(rd)["roles"], "Invalid agent")
    return rd/"agents"/code


def new(rd, source):
    main_only()
    staged = source.resolve() == (rd/"plan.json").resolve()
    require(not rd.exists() or (staged and set(rd.iterdir()) == {rd/"plan.json"}),
            "Round exists. Inspect it with status, do not reinitialize.")
    spec = json.loads(source.read_bytes())
    require(spec["round"] == rd.name and spec["roles"], "Wrong round or empty role list")
    for code, role in spec["roles"].items():
        require(re.fullmatch(r"A[1-9][0-9]*", code), "Bad role ID")
        require(all(role.get(k, "").strip() for k in ("title","goal","scope","own","verify","return")),
                f"Incomplete brief for {code}")
    fields = {"ROUND": rd.name, "QUESTION":spec["question"], "PARENT":spec["parent"],
              "COMPARISON":spec["comparison"], "SPLIT":digest(LOCK.read_bytes())}
    fields["ROLES"] = "\n".join(
        f"| [{code}](agents/{code}/AGENTS.md) | {r['title']} | {r['goal']} |" for code,r in spec["roles"].items())

    def render(name, extra=None):
        text = (TEMPLATES/name).read_text(encoding="utf-8")
        for key, value in {**fields, **(extra or {})}.items():
            text = text.replace("{{"+key+"}}", value)
        require("{{" not in text, f"Missing field in {name}")
        return text.encode()

    outputs = {"plan.json":source.read_bytes() if staged else pretty(spec), "rules.json":pretty(rules())}
    for name in ("ROUND.md","DOD.md","DECISION.md","RETURN_TEMPLATE.md"):
        outputs[name] = render(name)
    for code, role in spec["roles"].items():
        outputs[f"agents/{code}/AGENTS.md"] = render("TASK.md", {"AGENT":code, **role})
    rd.mkdir(parents=True, exist_ok=staged)
    for name, data in outputs.items():
        write_once(rd/name, data)
    print("PREPARED", rd.name, list(spec["roles"]), "No candidates executed.")


def check_rules(rd):
    require(json.loads((rd/"rules.json").read_bytes()) == rules(), "Evaluator changed since round setup")


def candidate_id(rd, code):
    sub = seat(rd, code)/"submission"
    require((sub/"method.py").is_file(), f"Missing {code} method.py")
    return fingerprint(sub)


def trial(rd, code, tag):
    from evaluate import evaluate
    binding = worker()
    if binding:
        require((rd.name,code) == (binding["round"],binding["agent"]), "Wrong assignment")
    check_rules(rd)
    require(re.fullmatch("[a-z0-9][a-z0-9_-]{0,31}", tag), "Use a new short trial ID")
    role = seat(rd, code)
    target = role/"artifacts"/tag
    require(not target.exists(), "Trial ID already used")
    model = candidate_id(rd, code)
    result = evaluate("explore", target, role/"submission", model)
    require(model == candidate_id(rd, code), "Submission changed during replay")
    print(json.dumps(result, indent=2))


def baseline(rd):
    from evaluate import evaluate
    main_only()
    check_rules(rd)
    target = rd/"review"
    r = evaluate("explore", target/"raw/explore/references")
    write_once(target/"explore-baselines.json", pretty(r))
    print("Exploration references", r["n_queries"], {k:round(v["ndcg10"],6) for k,v in r["metrics"].items()})


def slate_entry(rd, code):
    role = seat(rd, code)
    report = role/"RETURN.md"
    require(report.is_file() and report.stat().st_size > 0, f"Missing {code} RETURN.md")
    return dict(submission=candidate_id(rd,code), report=digest(report.read_bytes()))


def freeze(rd, stage, agents, reason):
    main_only()
    check_rules(rd)
    require(len(set(agents)) == len(agents) and agents and reason.strip(), "Specify candidates and rationale")
    target = rd/"review"/(stage+"-slate.json")
    require(not target.exists(), "Slate already frozen")
    entries = {c:slate_entry(rd,c) for c in agents}
    if stage == "confirmation":
        require(not list(ROUNDS.glob("*/review/confirmation-slate.json")), "Confirmation already reserved")
        require((rd/"review/validation.json").is_file(), "Finish validation first")
        validated = json.loads((rd/"review/validation-slate.json").read_bytes())["entries"]
        require(all(validated.get(k)==v for k,v in entries.items()), "Finalists must remain unchanged")
    write_once(target, pretty(dict(round=rd.name, stage=stage, reason=reason, rules=rules(),
                                  plan=digest((rd/"plan.json").read_bytes()), entries=entries)))
    print("Frozen", stage, list(entries), "No scores accessed")


def review(rd, stage):
    from evaluate import evaluate, interval
    import gzip
    main_only()
    check_rules(rd)
    root = rd/"review"
    slate = json.loads((root/(stage+"-slate.json")).read_bytes())
    require(slate["stage"] == stage and slate["round"] == rd.name and slate["rules"] == rules()
            and slate["plan"] == digest((rd/"plan.json").read_bytes()), "Changed round or protocol")
    for code, identity in slate["entries"].items():
        require(slate_entry(rd,code)==identity, f"{code} changed after freeze")
    reports, measurements = {}, {}
    for code, identity in slate["entries"].items():
        dest = root/"raw"/stage/code
        model = identity["submission"]
        if (dest/"metrics.json").exists():
            r = json.loads((dest/"metrics.json").read_bytes())
            require(r["stage"] == stage and r["submission"] == model and r["split"] == digest(LOCK.read_bytes())
                    and digest(gzip.decompress((dest/"per_query.jsonl.gz").read_bytes())) == r["per_query_sha256"],
                    "Invalid prior result")
        else:
            r = evaluate(stage, dest, seat(rd,code)/"submission", model)
        require(slate_entry(rd,code)==identity, f"{code} changed during replay")
        reports[code] = r
        records = gzip.decompress((dest/"per_query.jsonl.gz").read_bytes())
        measurements[code] = [(row["qid"], row["source"], row["candidate"]["ndcg10"])
                              for row in map(json.loads, records.splitlines())]
    comparisons = []
    for i, (a, left) in enumerate(measurements.items()):
        for b in list(measurements)[:i]:
            right = measurements[b]
            require([r[:2] for r in left] == [r[:2] for r in right], "Unpaired candidates")
            diff = [x[2]-y[2] for x,y in zip(left,right,strict=True)]
            comparisons.append(dict(method=a, reference=b, delta_ndcg10=sum(diff)/len(diff),
                                    ci95=interval(diff, [r[1] for r in left])))
    write_once(root/(stage+"-pairs.json"), pretty(comparisons))
    write_once(root/(stage+".json"), pretty(reports))
    print("Evidence recorded for", list(reports), "Main must review the evidence and sign the DoD.")


def status(rd):
    binding = worker()
    for code in plan_of(rd)["roles"]:
        if binding and (rd.name,code) != (binding["round"],binding["agent"]):
            continue
        role = seat(rd,code)
        print(code, "report", (role/"RETURN.md").is_file(), "method", (role/"submission/method.py").is_file())
    print("DoD unchecked:", (rd/"DOD.md").read_text(encoding="utf-8").count("- [ ]"))
    print("Main decision:", (rd/"DECISION.md").read_text(encoding="utf-8").splitlines()[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for action in ("new","status","baseline","bind","collect","trial","freeze","review"):
        p = commands.add_parser(action)
        p.add_argument("round")
        if action == "new":
            p.add_argument("--plan", type=Path, required=True)
        if action in ("bind","collect","trial"):
            p.add_argument("agent")
        if action in ("bind","collect"):
            p.add_argument("worktree", type=Path)
        if action == "trial":
            p.add_argument("tag")
        if action in ("freeze","review"):
            p.add_argument("stage", choices=["validation","confirmation"])
        if action == "freeze":
            p.add_argument("agents", nargs="+")
            p.add_argument("--reason", required=True)
    a = parser.parse_args()
    rd = folder(a.round)
    if a.cmd == "new":
        new(rd, a.plan)
    elif a.cmd == "status":
        status(rd)
    elif a.cmd == "baseline":
        baseline(rd)
    elif a.cmd in ("bind","collect"):
        from handoff import handoff
        main_only()
        check_rules(rd)
        handoff(rd, seat(rd,a.agent), a.worktree.resolve(), a.cmd)
    elif a.cmd == "trial":
        trial(rd, a.agent, a.tag)
    elif a.cmd == "freeze":
        freeze(rd, a.stage, a.agents, a.reason)
    elif a.cmd == "review":
        review(rd, a.stage)


if __name__ == "__main__":
    main()
