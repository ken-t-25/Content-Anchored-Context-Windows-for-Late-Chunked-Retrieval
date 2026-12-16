"""Small, non-overwriting MLDR train comparison of the two proposed extensions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.dependency import BoundaryRule, FEATURES
from latechunk.encoding import Encoder
from latechunk.selective import Settings, check_split, evaluate, layout_report, layouts, training_pairs
from latechunk.study_data import load_native, prepare_native
from latechunk.study_experiment import encoder_provenance, runtime_provenance, write_new_json

MODEL = "jinaai/jina-embeddings-v2-small-en"
REVISION = "44e7d1d6caec8c883c2d4b207588504d519788d0"


def read_train(path):
    with path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if (metadata.get("split") != "train" or metadata.get("dataset") != "conteb-mldr"
            or metadata.get("source", {}).get("split") != "train"):
        raise ValueError("Expected a native ConTEB MLDR train export")
    del metadata
    return load_native(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True, help="Evaluation panel from MLDR train")
    parser.add_argument("--fit-native", type=Path, help="Disjoint training sources for learned cuts")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--neighbor-weight", type=float, default=.5)
    parser.add_argument("--cache-size", type=int, default=4096)
    parser.add_argument("--p-min", type=float, default=.025)
    parser.add_argument("--p-max", type=float, default=.225)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-edits", action="store_true", help="Compare updates with fresh rebuilds")
    parser.add_argument("--plan-only", action="store_true", help="Tokenizer and data audit only")
    args = parser.parse_args(argv)
    if args.plan_only and args.check_edits:
        parser.error("--check-edits requires GPU inference")
    if args.out_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.out_dir}")
    if args.plan_only:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        enc = SimpleNamespace(tokenizer=tokenizer, max_length=8192, device="tokenizer-only",
                              tokenizer_revision=REVISION)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for inference. No CPU fallback.")
        enc = Encoder(MODEL, device="cuda", model_revision=REVISION, tokenizer_revision=REVISION)
    cfg = Settings(cap=args.cap, batch_size=args.batch_size, cache_size=args.cache_size,
                   weight=args.weight, neighbor_weight=args.neighbor_weight,
                   rule=BoundaryRule(p_min=args.p_min, p_max=args.p_max, seed=args.seed))
    cfg.validate(enc)
    evaluation = prepare_native(enc, read_train(args.native))
    fit = prepare_native(enc, read_train(args.fit_native)) if args.fit_native else None
    check_split(evaluation, fit)
    args.out_dir.mkdir(parents=True, exist_ok=False)

    def save(name, result):
        write_new_json(args.out_dir / f"{name}.json", result)
        print("Saved", name, flush=True)

    save("run", {
        "mode": "plan" if args.plan_only else "cuda", "dataset": evaluation.dataset, "split": evaluation.split,
        "config": asdict(cfg), "features": FEATURES, "encoder": encoder_provenance(enc),
        "runtime": runtime_provenance(enc), "fingerprints": evaluation.fingerprints,
        "coverage": evaluation.coverage, "fit_fingerprints": fit.fingerprints if fit else None,
        "fit_coverage": fit.coverage if fit else None,
    })
    if args.plan_only:
        report = {}
        for name, rule in (("content_anchored", None), ("constant", BoundaryRule(
                p_min=.125, p_max=.125, seed=cfg.rule.seed)), ("dependency_rule", cfg.rule)):
            groups = list(layouts(enc, evaluation, cfg, rule))
            report[name] = layout_report(groups, evaluation)
        if fit:
            report["training_pairs"] = sum(1 for _ in training_pairs(fit, enc, cfg.cap))
        save("plan", report)
        return
    result = evaluate(enc, evaluation, cfg, fit=fit, save=save, check_edits=args.check_edits)
    save("summary", result)
    print(json.dumps(result["methods"], indent=2))


if __name__ == "__main__":
    main()
