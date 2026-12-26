"""Lean update-cost study on the ConTEB Football held-out documents, with Jina or ModernColBERT + InSeNT.

Same design and checks as run_covid_qa_updates.py and run_colbert_updates.py: three edit histories per
document (first, middle and last chunk), each replacing one chunk at equal token length, inserting the original
text under a new ID and deleting it, then a title-prefix change, with no-op checks in between. One timed trial
per update, and fresh-rebuild verification on a length-stratified sample of documents.

Settings are each cap profile's selections (cap512, cap1024, cap2048) from the encoder's own Football
development run (scripts/run_football.py). Each unique setting runs once, under the first cap that selects it.

The cap check allows two known overruns and records each input's excess over its cap:
  * The group planner does not count the [SEP] between chunks (ColBERT input format) against the cap.
  * A single chunk longer than the cap still occupies its own group. Football has chunks over 512 tokens.

With --long-late-prefix (a run_football_llp.py development comparison.json), only Long Late + Prefix and
Content-Anchored run, each at its selected setting per cap profile, and the summary's paired contrast is
Content-Anchored minus Long Late + Prefix.

Example:
  python scripts/run_football_updates.py --encoder jina --native results/football/test.json \\
      --selection results/football/jina/development/comparison.json --out-dir results/football/jina/updates
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.anchored import is_anchor  # noqa: E402
from latechunk.development_checkpoint import MeasuredForwards  # noqa: E402
from latechunk.development_data import atomic_json, read_json, sha256_file  # noqa: E402
from latechunk.encoding import CHUNK_SEPARATOR_ATTR, pick_device  # noqa: E402
from latechunk.study_data import fingerprint, load_native, prepare_native  # noqa: E402
from latechunk.study_experiment import POLICIES, encoder_provenance, runtime_provenance  # noqa: E402
from scripts.run_covid_qa_updates import (  # noqa: E402
    BODY_EDITS, TRIALS, checks, downstream_boundary, summarize, verification_sample,
)
from scripts.run_football import CAPS, DATASET, PROJECT, base_config, load_encoder, selection_plan  # noqa: E402
from scripts.run_mldr_edits import POSITIONS, AuditUpdates, choose_sequences  # noqa: E402
from scripts.run_mldr_heldout import ATTENTION_CELLS, RESAMPLES  # noqa: E402
from scripts.run_study_edits import run_sequence  # noqa: E402

CAP_PROFILES = tuple(f"cap{cap}" for cap in CAPS)


def schedule(profiles: dict) -> dict:
    """Run each unique setting once, under the first cap profile that selects it."""
    seen, jobs = set(), {}
    for cap in CAP_PROFILES:
        jobs[cap] = {}
        for policy, choice in profiles[cap].items():
            if choice["variant_id"] not in seen:
                jobs[cap][policy] = choice["variant_id"]
                seen.add(choice["variant_id"])
    if any(choice["variant_id"] not in seen for choice in profiles["overall"].values()):
        raise ValueError("The cap profiles do not cover the overall profile")
    return jobs


def sequence_record(encoder, doc, seq, configs, meter, references, *, verify, trials):
    """run_mldr_edits.sequence_record with a cap check that allows separators and oversized single chunks."""
    audit = AuditUpdates(meter, trials)
    data = run_sequence(encoder, doc, seq, configs, measure=audit, fresh_references=references, verify=verify)
    replacement, inserted, snapshots = seq
    if replacement.token_ids == inserted.token_ids or len(inserted.token_ids) != len(replacement.token_ids):
        raise AssertionError("Expected a token-changing equal-length replacement")
    data.update(replacement_text=replacement.text, inserted_text_source_id=replacement.chunk_id,
                replacement_anchor=is_anchor(replacement.text, configs["content_anchored"].anchor_k)
                if "content_anchored" in configs else None,
                snapshot_hashes={op: fingerprint([(c.chunk_id, c.text, c.token_ids) for c in chunks])
                                 for op, chunks in snapshots.items()})
    data["initial_layouts"] = {k: v["group_map"] for k, v in data.pop("initial_build").items() if "group_map" in v}
    separator = len(getattr(encoder.tokenizer, CHUNK_SEPARATOR_ATTR, ()))
    separators = separator * (max(len(chunks) for chunks in snapshots.values()) - 1)
    longest = 2 + max(len(c.token_ids) for chunks in snapshots.values() for c in chunks)
    for op, methods in data["events"].items():
        if methods.keys() != configs.keys():
            raise AssertionError("Missing policy")
        for method, row in methods.items():
            row.update(audit.rows[op, method])
            limit = encoder.max_length if method == "late" else configs[method].context_cap
            row["cap_excess"] = max(0, row["max_input"] - limit)
            if row["max_input"] > encoder.max_length or row["max_input"] > max(limit, longest) + separators:
                raise AssertionError(f"Unexpected oversize input for {method} on {op}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", choices=("jina", "colbert"), required=True)
    parser.add_argument("--native", type=Path, required=True, help="test.json from split_football.py")
    parser.add_argument("--selection", type=Path, required=True, help="Development comparison.json, same encoder")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--limit-docs", type=int, help="Smoke/timing run on the first N documents only")
    parser.add_argument("--verify-docs", type=int, default=10, help="Documents checked against fresh rebuilds")
    parser.add_argument("--long-late-prefix", type=Path,
                        help="Long Late + Prefix development comparison.json: run it against Content-Anchored only")
    args = parser.parse_args()
    output = args.out_dir
    if (output / "summary.json").exists():
        parser.error(f"Completed run already exists in {output}. Use a new output directory.")
    if args.verify_docs < 0:
        parser.error("--verify-docs must be non-negative")

    native_payload = read_json(args.native)
    if native_payload["dataset"] != DATASET or native_payload["split"] != "test":
        raise ValueError("Expected the Football test manifest from split_football.py")
    selection = read_json(args.selection)
    if selection["encoder_kind"] != args.encoder or (
                selection["scope"] != "development" and args.limit_docs is None):
        raise ValueError("The selection must come from a full development run with the same encoder")
    if selection["source"]["study_split"] != native_payload["source"]["study_split"]:
        raise ValueError("Development and held-out manifests come from different split records")
    profiles, variants = selection_plan(selection, base_config())
    llp = None
    if args.long_late_prefix is not None:
        from scripts.run_football_llp import development_plan as llp_plan

        llp = read_json(args.long_late_prefix)
        if llp["encoder_kind"] != args.encoder or llp["source"]["study_split"] != native_payload["source"]["study_split"] \
                or (llp["scope"] != "development" and args.limit_docs is None):
            raise ValueError("The Long Late + Prefix selection must come from this encoder's development run")
        llp_variants = llp_plan(base_config())
        profiles = {name: {"long_late": {"variant_id": llp["profiles"][name]["variant_id"],
                                         "policy_config": llp["profiles"][name]["policy_config"]},
                           "content_anchored": profile["content_anchored"]} for name, profile in profiles.items()}
        variants = {key: value for key, value in variants.items()
                    if key in {p["content_anchored"]["variant_id"] for p in profiles.values()}}
        variants |= {p["long_late"]["variant_id"]: llp_variants[p["long_late"]["variant_id"]] for p in profiles.values()}
    jobs = schedule(profiles)
    device = args.device or pick_device()
    torch.manual_seed(0)
    encoder, _ = load_encoder(args.encoder, device)
    if selection["summary"]["provenance"]["encoder"] != encoder_provenance(encoder):
        raise ValueError("The encoder differs from the development encoder")
    dataset = prepare_native(encoder, load_native(args.native), limit_docs=args.limit_docs)
    if set(selection["documents"]) & {doc.doc_id for doc in dataset.documents}:
        raise ValueError("Held-out documents overlap the development documents")
    sequences, excluded = choose_sequences(encoder, dataset)
    if not sequences:
        raise ValueError("No eligible edits")
    sample = verification_sample(dataset, list(sequences), args.verify_docs)

    sources = [*sorted((PROJECT / "latechunk").glob("*.py")), Path(__file__).resolve(),
               *(PROJECT / "scripts" / name for name in ("run_football.py", "split_football.py",
                                                         "run_covid_qa_updates.py", "run_mldr_edits.py",
                                                         "run_study_edits.py", "run_football_llp.py"))]
    run_info = {
        "phase": "football-updates",
        "encoder_kind": args.encoder,
        "scope": "smoke" if args.limit_docs is not None else "held-out",
        "source": native_payload["source"],
        "dataset": dataset.dataset,
        "coverage": dataset.coverage,
        "fingerprints": dataset.fingerprints,
        "development_selection": {
            "path": str(args.selection.resolve().relative_to(PROJECT)) if args.selection.resolve().is_relative_to(PROJECT) else str(args.selection),
            "sha256": sha256_file(args.selection), "profiles": profiles},
        "long_late_prefix_selection": None if llp is None else {
            "path": str(args.long_late_prefix), "sha256": sha256_file(args.long_late_prefix),
            "note": "The long_late entries in profiles, jobs and results are Long Late + Prefix."},
        "jobs": jobs,
        "positions": POSITIONS,
        "body_edits": BODY_EDITS,
        "settings": {key: asdict(config) for key, (_, config) in variants.items()},
        "documents": list(sequences),
        "edit_exclusions": excluded,
        "verification_sample": sample,
        "trials": TRIALS,
        "design": "Phase 2 edit histories with one timed trial and rebuild verification on a sample only. "
                  "Times are single-trial wall times on this device and are indicative only.",
        "cap_check": "Inputs may exceed the cap by the uncounted [SEP] separators, or when one chunk alone is "
                     "longer than the cap. Each row records cap_excess.",
        "sources": {str(path.relative_to(PROJECT)): sha256_file(path) for path in sources},
        "encoder": encoder_provenance(encoder),
        "runtime": runtime_provenance(encoder),
        "device": device,
        "max_attention_cells": ATTENTION_CELLS,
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
    print(f"{args.encoder} on {dataset.dataset}: {len(sequences)} documents with edits ({len(excluded)} excluded), "
          f"{len(sample)} rebuild-verified, {len(variants)} settings on {device}", flush=True)

    lookup = {doc.doc_id: doc for doc in dataset.documents}
    documents = {}
    meter = MeasuredForwards(encoder, ATTENTION_CELLS)
    meter.install()
    try:
        if args.encoder == "jina":
            probe = encoder.tokenizer("Check the unpadded attention path.")["input_ids"]
            reference = meter.original([probe])[0]
            meter.use_zero_mask_fast_path()
            torch.testing.assert_close(meter([probe])[0], reference, atol=1e-5, rtol=1e-4)
        for number, (doc_id, histories) in enumerate(sequences.items(), 1):
            dest = output / "documents" / f"{number:03d}.json"
            verify = doc_id in sample
            if dest.exists():
                saved = read_json(dest)
                if saved["identity"] != run_id or saved["doc_id"] != doc_id:
                    raise ValueError(f"Incompatible checkpoint {dest}")
                documents[doc_id] = saved
                continue
            doc = lookup[doc_id]
            caps = {}
            for cap, plan in jobs.items():
                if not plan:
                    continue
                configs = {policy: variants[key][1] for policy, key in plan.items()}
                references = {}
                caps[cap] = {}
                for position, seq in histories.items():
                    record = sequence_record(encoder, doc, seq, configs, meter, references,
                                             verify=verify, trials=TRIALS)
                    replacement, _, snapshots = seq
                    record["variant_ids"] = dict(plan)
                    record["downstream"] = {}
                    for operation in BODY_EDITS:
                        order = [chunk.chunk_id for chunk in snapshots[operation]]
                        index = order.index(replacement.chunk_id)
                        after = set(order[downstream_boundary(operation, index) + 1:])
                        record["downstream"][operation] = {
                            policy: sum(key in after for key in row["changed_ids"])
                            for policy, row in record["events"][operation].items()
                        }
                    record.pop("replacement_text", None)
                    caps[cap][position] = record
                references.clear()
            saved = {"identity": run_id, "doc_id": doc_id, "status": "verified" if verify else "counted",
                     "wrapped_tokens": len(doc.chunked.input_ids), "caps": caps,
                     "chunks": [{"id": c.chunk_id, "tokens": len(c.token_ids), "anchor": is_anchor(c.text, 8)}
                                for c in doc.chunks]}
            atomic_json(dest, saved)
            documents[doc_id] = saved
            gc.collect()
            memory = ""
            if device == "mps":
                torch.mps.empty_cache()
                memory = f" mps_driver={torch.mps.driver_allocated_memory() / 2**30:.1f}GB"
            elif device.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"{saved['status'].upper()} {number}/{len(sequences)} source={doc_id} "
                  f"tokens={saved['wrapped_tokens']}{memory}", flush=True)
    finally:
        meter.close()

    if set(profiles["overall"]) != (set(POLICIES) if llp is None else {"long_late", "content_anchored"}):
        raise ValueError("Missing policy in the overall profile")
    result = {"status": "complete", "run_identity": run_id, "checks": checks(documents),
              "profiles": summarize(documents, profiles)}
    if llp is not None:
        result["note"] = "long_late is Long Late + Prefix in every profile"
        for data in result["profiles"].values():
            data["methods"]["long_late_prefix"] = data["methods"].pop("long_late")
            data["content_anchored_minus_long_late_prefix"] = data.pop("content_anchored_minus_long_late")
    atomic_json(output / "summary.json", result)
    for name, data in result["profiles"].items():
        print(f"\n[{name}] mean per body edit")
        for row in data["methods"].values():
            print(f"  {row['variant_id']:38s} tokens={row['mean_refreshed_input_tokens']:9.1f} "
                  f"writes={row['mean_rewritten_vectors']:6.2f} calls={row['mean_encoder_calls']:5.2f} "
                  f"downstream={row['mean_downstream_rewrites']:6.2f} s={row['mean_total_seconds']:.3f}")
        contrast = next(key for key in data if key.startswith("content_anchored_minus"))
        tokens = data[contrast]["refreshed_input_tokens"]
        print(f"  {contrast} tokens {tokens['estimate']:.1f} {tokens['interval_95']} saving {tokens['saving_percent']:.1f}%")
    print(f"\nChecks: {result['checks']['updates']} updates, {result['checks']['rebuild_verified_updates']} "
          f"rebuild-verified, max error {result['checks']['max_abs_rebuild_error']:.2e}")
    print(f"Saved {output / 'summary.json'}")


if __name__ == "__main__":
    main()
