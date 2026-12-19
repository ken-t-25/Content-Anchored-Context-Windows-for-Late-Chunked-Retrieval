"""Offline contract tests. All Git operations use a disposable, unrelated repository."""
import gzip
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate
import panel


def sample(qid="q", source="D"):
    seeds = [f"x_{j}" for j in range(10)]
    ids = seeds + ["x_10"]
    return dict(qid=qid, source=source, gold=seeds[0],
                x=dict(seeds=seeds, near={s:ids[max(0,i-1):i+2] for i,s in enumerate(seeds)},
                       raw={s:1-i/20 for i,s in enumerate(ids)}, text="q",tokens=dict.fromkeys(ids, 64)),
                local={s:i/10 for i,s in enumerate(ids)}, signatures=dict.fromkeys(ids,"same"))


def test_partition_is_by_source_and_stable():
    pairs = [(str(i), f"s{i}") for i in range(7326)]
    p = panel.partition(pairs)
    assert p == panel.partition(reversed(pairs))
    assert p == panel.partition(pairs + [("extra","s12")])
    assert [list(p.values()).count(k) for k in panel.PARTS] == [4396,1465,1465]
    with pytest.raises(ValueError):
        panel.partition(pairs + [("1","another")])


def test_cost_visibility_and_deduplication():
    r = sample()
    def plan(x):
        assert set(x) == {"text","seeds","near","raw","tokens"}
        chosen = x["seeds"][:2]
        x["seeds"].clear()
        return chosen
    def rank(x, local):
        assert list(local) == x["seeds"][:2]
        return x["seeds"]
    top, uses = evaluate.predict(SimpleNamespace(plan=plan,rank=rank), r)
    result = evaluate.measure(r,top,uses)
    assert result["tokens"] == 64 and result["windows"] == 1 and result["targets"] == 2
    assert result["ndcg10"] == result["recall10"] == result["hit1"] == 1
    assert evaluate.measure(r,top,[])["tokens"] == 0


@pytest.mark.parametrize("bad", [["outside"],["x_1","x_1"]])
def test_forbidden_lookups_and_rankings(bad):
    with pytest.raises(ValueError):
        evaluate.predict(SimpleNamespace(plan=lambda x:bad, rank=lambda x,s:x["seeds"]), sample())
    with pytest.raises(ValueError):
        evaluate.predict(SimpleNamespace(plan=lambda x:[], rank=lambda x,s:bad), sample())


def test_reference_scopes_and_bootstrap():
    r = sample()
    pairs = [evaluate.reference(n,r["x"],r["local"]) for n in evaluate.REFERENCE]
    assert [len(used) for _,used in pairs] == [0,4,10,11]
    assert all(len(set(a)) == 10 for a,_ in pairs)
    assert evaluate.interval([1,0,-1], ["s1","s1","s2"], 1000) == [-1,.5]


def test_handoff_and_freeze(tmp_path):
    root, wt = tmp_path/"main", tmp_path/"worker"
    root.mkdir()
    rel = panel.HERE.relative_to(panel.ROOT)
    dest = root/rel
    dest.mkdir(parents=True)
    def git(*args):
        subprocess.run(["git","-c","core.fsmonitor=false","-c","user.name=Fixture",
                        "-c","user.email=fixture@example.invalid","-c","commit.gpgsign=false",*args],
                       cwd=root, check=True, capture_output=True)
    git("init","-q")
    (root/"latechunk").mkdir()
    (root/"latechunk/__init__.py").write_bytes(b"")
    shutil.copyfile(panel.ROOT/"latechunk/retrieval.py",root/"latechunk/retrieval.py")
    git("add","latechunk")
    git("commit","-qm","Fixture")
    git("worktree","add","--detach",str(wt),"HEAD")
    for f in ("AGENTS.md","BEST_OF_N.md"):
        shutil.copyfile(panel.ROOT/f,root/f)
    for f in ("panel.py","bon.py","evaluate.py","handoff.py",".gitignore"):
        shutil.copyfile(panel.HERE/f,dest/f)
    shutil.copytree(panel.HERE/"templates",dest/"templates")
    parts = {}
    (dest/"private").mkdir()
    for part in panel.PARTS:
        records = [sample(part+str(i),part+"s"+str(i)) for i in range(4)]
        raw = b"".join(panel.encode(r) for r in records)
        spec = sorted((r["qid"],r["source"]) for r in records)
        parts[part] = dict(rows_sha256=panel.digest(raw),queries=4,
                           membership_sha256=panel.digest(panel.encode(spec)))
        (dest/"private"/(part+".jsonl.gz")).write_bytes(gzip.compress(raw))
    (dest/"split-v1.json").write_bytes(panel.pretty({"parts":parts}))

    def cli(cwd,*args,ok=True):
        proc = subprocess.run([sys.executable,"-B",str(rel/"bon.py"),*args],cwd=cwd,
                              capture_output=True,encoding="utf8",errors="replace")
        assert (proc.returncode==0)==ok,proc.stdout+proc.stderr
        return proc.stdout+proc.stderr

    src = panel.HERE/"rounds/r001/plan.json"
    cli(root,"new","r001","--plan",str(src))
    cli(root,"new","r001","--plan",str(src),ok=False)
    cli(root,"bind","r001","A1",str(wt))
    assert (wt/rel/"ASSIGNMENT.md").read_bytes()==(dest/"rounds/r001/agents/A1/AGENTS.md").read_bytes()
    assert sorted(f.name for f in (wt/rel/"private").iterdir())==["explore.jsonl.gz","worker.json"]
    assert not (wt/rel/"rounds/r001/agents/A2").exists()
    assert "Main" in cli(wt,"freeze","r001","validation","A1","--reason","fixture",ok=False)
    assert "Wrong assignment" in cli(wt,"trial","r001","A2","test",ok=False)
    agent = Path("rounds/r001/agents/A1")
    sub = wt/rel/agent/"submission"
    sub.mkdir()
    method = b"def plan(x):return []\ndef rank(x,local):return x['seeds']\n"
    (sub/"method.py").write_bytes(method)
    (sub.parent/"RETURN.md").write_bytes(b"Fixture only")
    cli(wt,"trial","r001","A1","first")
    # Signing off a Main task during the trial must not invalidate the worker's unchanged copy.
    with (dest/"rounds/r001/DOD.md").open("a",encoding="utf-8") as checklist:
        checklist.write("\nMain review in progress\n")
    (wt/"unexpected.txt").write_bytes(b"out of scope")
    assert "Out-of-scope" in cli(root,"collect","r001","A1",str(wt),ok=False)
    (wt/"unexpected.txt").unlink()
    cli(root,"collect","r001","A1",str(wt))
    cli(root,"trial","r001","A1","replay")
    folder = dest/agent/"artifacts"
    assert (folder/"first/metrics.json").read_bytes()==(folder/"replay/metrics.json").read_bytes()
    assert "Finish validation" in cli(root,"freeze","r001","confirmation","A1","--reason","early",ok=False)
    cli(root,"freeze","r001","validation","A1","--reason","fixture")
    code = dest/agent/"submission/method.py"
    code.write_bytes(method+b"# changed")
    assert "changed after freeze" in cli(root,"review","r001","validation",ok=False)
    code.write_bytes(method)
    cli(root,"review","r001","validation")
    cli(root,"freeze","r001","confirmation","A1","--reason","fixture")
    cli(root,"review","r001","confirmation")
    assert "already frozen" in cli(root,"freeze","r001","confirmation","A1","--reason","again",ok=False)
    assert "PREPARED" in cli(root,"status","r001")
