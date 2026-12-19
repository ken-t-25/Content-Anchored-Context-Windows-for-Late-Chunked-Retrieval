"""Verify the three membership digests and the four archived exploration controls only."""
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O")
here = Path(__file__).resolve().parent
home = here.parents[2]
archive = home.parents[2]/"results/research-integration/mldr-neighbor-validation-20261218"
lock = json.loads((home/"split-v1.json").read_bytes())
members = {k:{} for k in lock["parts"]}
with (home/"private/membership.csv").open() as f:
    for row in csv.DictReader(f):
        members[row["part"]][row["qid"]] = row["source"]
for a,b in itertools.combinations(members.values(),2):
    assert not set(a)&set(b) and not set(a.values())&set(b.values())
for name, group in members.items():
    spec = lock["parts"][name]
    assert spec["sources"] == len(set(group.values())) == len(group) == spec["queries"]
    data = (json.dumps(sorted(group.items()), ensure_ascii=False,separators=(",",":"))+"\n").encode()
    assert spec["membership_sha256"] == hashlib.sha256(data).hexdigest()

def select(name):
    with (archive/"evaluation"/(name+".csv")).open() as f:
        return {r["qid"]:r for r in csv.DictReader(f) if r["qid"] in members["explore"]}

pri, alt = select("per_query_ndcg"),select("secondary_queries")
record = json.loads((here/"explore-baselines.json").read_bytes())
raw = gzip.decompress((here/"raw/explore/references/per_query.jsonl.gz").read_bytes())
assert hashlib.sha256(raw).hexdigest()==record["per_query_sha256"]
rows = [json.loads(x) for x in raw.splitlines()]
assert len(pri)==len(alt)==len(rows)==len(members["explore"])==4396
assert set(r["qid"] for r in rows)==set(members["explore"])
for r in rows:
    p,a = pri[r["qid"]],alt[r["qid"]]
    assert p["source"]==a["source"]==r["source"]==members["explore"][r["qid"]]
    assert r["independent"]==float(p["independent"])
    assert r["rrf3"]==float(p["k3"])
    assert r["cos3"]==float(a["cos3"])
    assert r["cos10"]==float(p["score_cosine"])
print("Exact nDCG agreement for",len(rows)*4,"query/reference pairs.",
      "Disjoint sources",{k:len(v) for k,v in members.items()})
