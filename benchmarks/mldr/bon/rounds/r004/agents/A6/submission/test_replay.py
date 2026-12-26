"""Checks for branch accounting and the explore-only report."""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("r004_a6_replay", HERE / "replay.py")
replay = importlib.util.module_from_spec(spec)
saved_path = sys.path.copy()
try:
    spec.loader.exec_module(replay)
finally:
    sys.path[:] = saved_path


def test_shared_signature_billed_once_and_closed_free():
    method = replay.load_method(HERE)
    seeds = [f"group_{i}_0" for i in range(10)]
    raw = dict.fromkeys(seeds, .1)
    x = dict(seeds=seeds, raw=raw, near={s: [s] for s in seeds},
             tokens=dict.fromkeys(seeds, 125))
    row = dict(x=x, signatures={s: i // 2 for i, s in enumerate(seeds)},
               gold=seeds[0], local=dict.fromkeys(seeds, .2))
    branch, ranks, stats, used = replay.score(row, method)
    assert branch == "open" and ranks["final"] == ranks["H"]
    assert used == seeds and stats["final"] == stats["G"]
    assert [stats["final"][key] for key in replay.COSTS] == [10, 5, 625]
    raw[seeds[0]] = .2
    branch, ranks, stats, used = replay.score(row, method)
    assert branch == "closed" and ranks["final"] == ranks["G"] == ranks["closed"]
    assert used == [] and [stats["final"][key] for key in replay.COSTS] == [0, 0, 0]


def test_nearest_rank_and_paired_counts():
    data = [dict.fromkeys((*replay.QUALITY, *replay.COSTS, "active"), i) for i in range(1, 21)]
    avg = replay.summary(data)
    assert (avg["tokens"], avg["tokens_p95"], avg["tokens_peak"]) == (10.5, 19, 20)
    positions = [dict(G=a, final=b) for a,b in [(0,1),(1,2),(9,0),(0,0),(10,7)]]
    p = replay.paired(positions, "G", "final")
    assert p["won"] == p["lost"] == 2
    assert p["top10_in"] == p["top10_out"] == p["first_in"] == p["first_out"] == 1
