"""Cross-check independent control replay and the analytic mixed distribution."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("r003_controls", Path(__file__).with_name("controls.py"))
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)


def test_non_monotone_same_doc_seeds():
    seeds = ["doc_x_0", "doc_x_1"] + [f"d{i}_1" for i in range(8)]
    raw = dict.fromkeys(seeds, 0.0)
    raw.update(doc_x_0=0.1, doc_x_1=0.10001, doc_x_2=-0.02)
    near = {s: [s] for s in seeds}
    near["doc_x_1"] += ["doc_x_2"]
    routes = list(controls.routes({"raw": raw, "near": near, "seeds": seeds}))
    assert routes[1][3]["doc_x"] == 0.10001
    assert routes[1][2] == seeds + ["doc_x_2"]
    assert routes[3][2] == []


def test_mixed_cost_is_quantile_of_distribution():
    opened = [dict(targets=10, windows=9, tokens=n) for n in range(1, 101)]
    assert controls.mixture_p95(0.5, opened)["tokens"] == 90
    assert controls.mixture_p95(0.04, opened)["tokens"] == 0
    assert controls.mix(0.25, {"tokens": 100}, {"tokens": 0}) == {"tokens": 25}
