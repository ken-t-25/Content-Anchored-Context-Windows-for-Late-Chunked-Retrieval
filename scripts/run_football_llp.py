"""ConTEB Football: Long Late + Prefix control, with Jina or ModernColBERT + InSeNT.

Long Late + Prefix is Long Late whose every window also reads the document lead (study_prefix, at most 64
tokens), the same lead Content-Anchored with a prefix and Independent + Prefix use. Each window still fits the
cap. It separates the benefit of the lead from the benefit of the grouping.

  --phase development  evaluates Long Late + Prefix at caps 512, 1024 and 2048, overlap cap/8 and cap/4, on the
                       Football development documents, and selects per profile (overall and each cap) with the
                       MLDR rule: highest development nDCG@10, then lowest input tokens within 0.01.
  --phase held-out     evaluates the selected settings once on the held-out documents and compares them with the
                       Content-Anchored, Long Late and Independent + Prefix results of the completed held-out run
                       (scripts/run_football.py), reading their saved per-query results. The data fingerprints and
                       the encoder must match that run.

Pre-declared before the held-out run: Content-Anchored is non-inferior to Long Late + Prefix in the overall
profile if the lower 95% bound of their nDCG@10 difference exceeds -0.02.

Example:
  python scripts/run_football_llp.py --encoder jina --phase development \\
      --native results/football/development.json --out-dir results/football/jina/long-late-prefix/development
  python scripts/run_football_llp.py --encoder jina --phase held-out --native results/football/test.json \\
      --selection results/football/jina/long-late-prefix/development/comparison.json \\
      --heldout results/football/jina/heldout --out-dir results/football/jina/long-late-prefix/heldout
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.development_checkpoint import MeasuredForwards  # noqa: E402
from latechunk.development_data import atomic_json, read_json, sha256_file  # noqa: E402
from latechunk.development_selection import DEFAULT_QUALITY_TOLERANCE  # noqa: E402
from latechunk.encoding import pick_device  # noqa: E402
from latechunk.study_data import fingerprint, load_native, prepare_native  # noqa: E402
from latechunk.study_experiment import (  # noqa: E402
    NONINFERIORITY_MARGIN, StudyConfig, encoder_provenance, runtime_provenance, source_paired_bootstrap,
)
from scripts.run_colbert_insent import VARIANTS  # noqa: E402
from scripts.run_football import (  # noqa: E402
    CAPS, DATASET, PROJECT, SPLITS, base_config, evaluate_colbert, load_encoder,
)
from scripts.run_mldr_heldout import ATTENTION_CELLS, METRICS, RESAMPLES, evaluate  # noqa: E402

POLICY = "long_late_prefix"
PROFILES = ("overall", *(f"cap{cap}" for cap in CAPS))
# (treatment, baseline) over policies; long_late_prefix comes from this run, the others from the held-out run.
CONTRASTS = (("content_anchored", POLICY), (POLICY, "long_late"), (POLICY, "naive_prefix"))


def variant_id(cap: int, overlap: int) -> str:
    return f"{POLICY}-cap{cap}-overlap{overlap}"


def development_plan(base: StudyConfig) -> dict:
    return {variant_id(cap, overlap): ("long_late", replace(base, context_cap=cap, overlap=overlap, anchor_prefix=True))
            for cap in CAPS for overlap in (cap // 8, cap // 4)}


def select(results: dict, variants: dict) -> dict:
    """The MLDR rule per profile: best nDCG@10, then fewest input tokens within the tolerance."""
    def choose(keys):
        best = max(results[k]["ndcg@10"] for k in keys)
        eligible = [k for k in keys if results[k]["ndcg@10"] + DEFAULT_QUALITY_TOLERANCE >= best]
        key = min(eligible, key=lambda k: (results[k]["input_tokens"], -results[k]["ndcg@10"],
                                           -results[k]["recall@10"], k))
        config = variants[key][1]
        return {"variant_id": key, "policy_config": {"context_cap": config.context_cap, "overlap": config.overlap,
                                                     "anchor_prefix": True},
                "best_ndcg@10": best, "ndcg@10": results[key]["ndcg@10"],
                "input_tokens": results[key]["input_tokens"]}
    profiles = {"overall": choose(list(variants))}
    for cap in CAPS:
        profiles[f"cap{cap}"] = choose([k for k, (_, c) in variants.items() if c.context_cap == cap])
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", choices=("jina", "colbert"), required=True)
    parser.add_argument("--phase", choices=tuple(SPLITS), required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Long Late + Prefix development comparison.json (held-out)")
    parser.add_argument("--heldout", type=Path, help="Completed run_football.py held-out directory (held-out)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--limit-docs", type=int)
    args = parser.parse_args()
    output = args.out_dir
    if (output / "comparison.json").exists():
        parser.error(f"Completed run already exists in {output}. Use a new output directory.")
    held_out = args.phase == "held-out"
    if held_out != (args.selection is not None) or held_out != (args.heldout is not None):
        parser.error("--selection and --heldout are required for, and only for, the held-out phase")

    native_payload = read_json(args.native)
    if native_payload["dataset"] != DATASET or native_payload["split"] != SPLITS[args.phase]:
        raise ValueError(f"Expected the Football {SPLITS[args.phase]} manifest from split_football.py")
    base = base_config()
    all_variants = development_plan(base)
    selection = previous = previous_run = None
    if held_out:
        selection = read_json(args.selection)
        previous = read_json(args.heldout / "comparison.json")
        previous_run = read_json(args.heldout / "run.json")
        for record in (selection, previous):
            if record["encoder_kind"] != args.encoder or record["source"]["study_split"] != native_payload["source"]["study_split"]:
                raise ValueError("Selection and held-out run must use this encoder and split record")
        if selection["scope"] != "development" and args.limit_docs is None:
            raise ValueError("The selection must come from a full development run")
        chosen = {choice["variant_id"] for choice in selection["profiles"].values()}
        variants = {key: all_variants[key] for key in all_variants if key in chosen}
    else:
        variants = all_variants

    device = args.device or pick_device()
    torch.manual_seed(0)
    encoder, weight = load_encoder(args.encoder, device)
    for method, config in variants.values():
        config.validate(encoder.max_length, method=method)
    dataset = prepare_native(encoder, load_native(args.native), limit_docs=args.limit_docs)
    if args.limit_docs is None and dataset.coverage["excluded_documents"]:
        raise ValueError(f"Unexpected exclusions: {dataset.coverage['excluded_documents']}")
    query_hashes = sorted({fingerprint(q.text) for q in dataset.queries})
    doc_ids = sorted(doc.doc_id for doc in dataset.documents)
    if held_out:
        if set(query_hashes) & set(selection["query_text_hashes"]) or set(doc_ids) & set(selection["documents"]):
            raise ValueError("Held-out documents or query texts overlap the development run")
        if selection["encoder"] != encoder_provenance(encoder) or previous_run["encoder"] != encoder_provenance(encoder):
            raise ValueError("The encoder differs from the development or held-out run")
        if args.limit_docs is None and previous_run["fingerprints"] != dataset.fingerprints:
            raise ValueError("The held-out data differ from the completed held-out run")

    sources = [*sorted((PROJECT / "latechunk").glob("*.py")), Path(__file__).resolve(),
               PROJECT / "scripts/run_football.py", PROJECT / "scripts/run_mldr_heldout.py"]
    if args.encoder == "colbert":
        sources += [PROJECT / "scripts/run_colbert_insent.py", PROJECT / "scripts/run_insent_maxsim.py"]
    rel = lambda p: str(p.resolve().relative_to(PROJECT)) if p.resolve().is_relative_to(PROJECT) else str(p)  # noqa: E731
    run_info = {
        "phase": f"football-long-late-prefix-{args.phase}",
        "encoder_kind": args.encoder,
        "scope": "smoke" if args.limit_docs is not None else args.phase,
        "source": native_payload["source"],
        "dataset": dataset.dataset,
        "coverage": dataset.coverage,
        "fingerprints": dataset.fingerprints,
        "base_study_config": asdict(base),
        "settings": {key: asdict(config) for key, (_, config) in variants.items()},
        "selection": None if selection is None else {"path": rel(args.selection), "sha256": sha256_file(args.selection),
                                                     "profiles": selection["profiles"]},
        "compared_heldout_run": None if previous is None else {
            "path": rel(args.heldout), "comparison_sha256": sha256_file(args.heldout / "comparison.json"),
            "run_identity": previous["run_identity"]},
        "noninferiority_rule": "Declared before the held-out run: Content-Anchored minus Long Late + Prefix nDCG@10, "
                               "overall profile, lower 95% bound above -0.02.",
        "sources": {str(path.relative_to(PROJECT)): sha256_file(path) for path in sources},
        "encoder": encoder_provenance(encoder),
        "runtime": runtime_provenance(encoder),
        "device": device,
        "replicates": RESAMPLES,
        "seed": 0,
    }
    run_info = json.loads(json.dumps(run_info))
    run_id = fingerprint(run_info)
    run_path = output / "run.json"
    if run_path.exists() and read_json(run_path) != run_info:
        raise ValueError("Existing results have a different run identity; use a new --out-dir")
    if not run_path.exists():
        atomic_json(run_path, run_info)
    print(f"{args.encoder} long-late-prefix {args.phase}: {len(dataset.documents)} documents, "
          f"{len(dataset.queries)} queries; {len(variants)} settings on {device}", flush=True)

    meter = MeasuredForwards(encoder, ATTENTION_CELLS)
    meter.install()
    try:
        if args.encoder == "jina":
            probe = encoder.tokenizer("Check the unpadded attention path.")["input_ids"]
            reference = meter.original([probe])[0]
            meter.use_zero_mask_fast_path()
            torch.testing.assert_close(meter([probe])[0], reference, atol=1e-5, rtol=1e-4)
            results, query_stats = evaluate(encoder, dataset, variants, meter, output, run_id, base.query_batch_size)
        else:
            results, query_stats = evaluate_colbert(encoder, dataset, variants, meter, output, run_id, weight,
                                                    base.query_batch_size, device)
    finally:
        meter.close()
    suffixes = ("",) if args.encoder == "jina" else tuple(VARIANTS.values())
    strip = {key: {k: v for k, v in row.items() if not k.startswith("per_query")} for key, row in results.items()}
    result = {"status": "complete", "run_identity": run_id, "encoder_kind": args.encoder, "scope": run_info["scope"],
              "source": native_payload["source"], "encoder": run_info["encoder"], "documents": doc_ids,
              "query_text_hashes": query_hashes, "query_encoding": query_stats}
    if not held_out:
        result["profiles"] = select(results, variants)
    else:
        compared = {}
        for name in PROFILES:
            methods = {POLICY: selection["profiles"][name]["variant_id"],
                       **{p: previous["profiles"][name]["methods"][p] for p in ("content_anchored", "long_late",
                                                                                 "naive_prefix")}}
            rows = {p: results[v] if p == POLICY else read_json(args.heldout / "variants" / v / "result.json")
                    for p, v in methods.items()}
            if args.limit_docs is not None:  # Smoke runs compare on their own queries only.
                keep = results[methods[POLICY]]["per_query"].keys()
                rows = {p: {k: ({q: r for q, r in v.items() if q in keep} if k.startswith("per_query") else v)
                            for k, v in row.items()} for p, row in rows.items()}
            out = {}
            for a, b in CONTRASTS:
                out[f"{a}_minus_{b}"] = {
                    (suffix or "primary"): {metric: source_paired_bootstrap(
                        rows[a][f"per_query{suffix}"], rows[b][f"per_query{suffix}"], metric,
                        replicates=RESAMPLES, seed=0) for metric in METRICS}
                    for suffix in suffixes}
            primary = out[f"content_anchored_minus_{POLICY}"]["primary"]["ndcg@10"]
            compared[name] = {
                "methods": methods,
                "ndcg@10": {p: rows[p]["ndcg@10"] for p in methods},
                "source_paired_bootstrap": out,
                "noninferiority": {"contrast": f"content_anchored_minus_{POLICY}_ndcg@10",
                                   "lower_bound_threshold": NONINFERIORITY_MARGIN,
                                   "meets_threshold": primary["interval_95"][0] > NONINFERIORITY_MARGIN},
            }
        result["profiles"] = compared
    result["variants"] = strip
    atomic_json(output / "comparison.json", result)

    for key, row in sorted(strip.items(), key=lambda item: -item[1]["ndcg@10"]):
        print(f"{key:40s} nDCG@10={row['ndcg@10']:.4f} Recall@10={row['recall@10']:.4f} "
              f"tokens={row['input_tokens']:,}")
    for name, profile in result["profiles"].items():
        if not held_out:
            print(f"[{name}] {profile['variant_id']}")
            continue
        for contrast, by_variant in profile["source_paired_bootstrap"].items():
            ndcg = by_variant["primary"]["ndcg@10"]
            print(f"[{name}] {contrast}: {ndcg['estimate']:+.5f} {[round(x, 5) for x in ndcg['interval_95']]}")
    print(f"Saved {output / 'comparison.json'}")


if __name__ == "__main__":
    main()
