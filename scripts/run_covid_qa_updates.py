"""Lean update-cost study on a ConTEB transfer dataset (COVID-QA), using the MLDR Phase 2 edit design.

Each eligible document gets three edit histories, starting at its first, middle and last chunk. Each
history replaces one chunk at equal token length, inserts the original text under a new ID, deletes that
ID, then applies a title-prefix change, with no-op checks in between. The 15 settings come from the
MLDR development summary, as in run_covid_qa_transfer.py.

Compared with Phase 2 (scripts/run_mldr_edits.py), this run is lean:
  * One timed trial per update instead of two. Times are single-trial wall times on the given device
    and are indicative only.
  * Fresh-rebuild verification runs only on a length-stratified sample of documents (--verify-docs),
    including the longest. Every update still passes the no-op, retrieval-ID, Sticky content and
    Content-Anchored partition checks, and the forward-pass audit of tokens, cache reuse and writes.

Results are checkpointed per document, so an interrupted run resumes where it stopped.

Example:
  python scripts/run_covid_qa_updates.py --native results/conteb-transfer/covid-qa.json \
      --out-dir results/conteb-transfer/covid-qa-updates --device mps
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
from latechunk.encoding import Encoder, pick_device  # noqa: E402
from latechunk.study_data import fingerprint, load_native, prepare_native  # noqa: E402
from latechunk.study_experiment import (  # noqa: E402
    POLICIES, encoder_provenance, runtime_provenance, source_paired_bootstrap,
)
from scripts.run_covid_qa_transfer import (  # noqa: E402
    DEVELOPMENT_SUMMARY, PROJECT, check_transfer_data, plan_from_summary,
)
from scripts.run_mldr_edits import POSITIONS, choose_sequences, sequence_record  # noqa: E402
from scripts.run_mldr_heldout import ATTENTION_CELLS, RESAMPLES  # noqa: E402

CAPS = ("cap4096", "cap1024", "cap2048")
BODY_EDITS = ("replace", "insert", "delete")
TRIALS = 1
COSTS = ("refreshed_input_tokens", "rewritten_vectors", "removed_vectors", "encoder_calls",
         "refreshed_groups", "downstream_rewrites", "total_seconds")


def schedule(profiles: dict) -> dict:
    """Run each unique setting once, under the first cap profile that selects it."""
    seen, jobs = set(), {}
    for cap in CAPS:
        jobs[cap] = {}
        for policy, choice in profiles[cap].items():
            if choice["variant_id"] not in seen:
                jobs[cap][policy] = choice["variant_id"]
                seen.add(choice["variant_id"])
        if not {"sticky", "long_late", "content_anchored"} <= jobs[cap].keys():
            raise ValueError(f"{cap} lacks a context-dependent policy")
    if any(choice["variant_id"] not in seen for choice in profiles["overall"].values()):
        raise ValueError("The cap profiles do not cover the overall profile")
    return jobs


def verification_sample(dataset, doc_ids: list[str], count: int) -> list[str]:
    """Evenly spaced by wrapped length, always including the shortest and the longest document."""
    lengths = {doc.doc_id: len(doc.chunked.input_ids) for doc in dataset.documents}
    ordered = sorted(doc_ids, key=lambda doc_id: (lengths[doc_id], doc_id))
    if count >= len(ordered):
        return ordered
    if count == 1:
        return [ordered[-1]]
    return sorted({ordered[round(i * (len(ordered) - 1) / (count - 1))] for i in range(count)},
                  key=ordered.index)


def downstream_boundary(operation: str, index: int) -> int:
    """Last snapshot position belonging to the edit. Positions after it are downstream."""
    return index + 1 if operation == "insert" else index


def edit_rows(documents: dict, profiles: dict) -> dict:
    """{profile: {policy: {edit_id: row}}} for body edits, with the source document ID for pairing."""
    rows = {}
    for name, selection in profiles.items():
        rows[name] = {}
        for policy, choice in selection.items():
            per_edit = {}
            for doc_id, saved in documents.items():
                for cap, results in saved["caps"].items():
                    for position, history in results.items():
                        for operation in BODY_EDITS:
                            row = history["events"][operation].get(policy)
                            if row is None or history["variant_ids"][policy] != choice["variant_id"]:
                                continue
                            per_edit[f"{doc_id}:{position}:{operation}"] = {
                                "source_doc_id": doc_id,
                                **{key: row[key] for key in COSTS if key in row},
                                "downstream_rewrites": history["downstream"][operation][policy],
                            }
            rows[name][policy] = per_edit
    return rows


def summarize(documents: dict, profiles: dict) -> dict:
    rows = edit_rows(documents, profiles)
    summary = {}
    for name, selection in profiles.items():
        methods = {}
        for policy, choice in selection.items():
            per_edit = rows[name][policy]
            if not per_edit:
                raise ValueError(f"No edits recorded for {choice['variant_id']}")
            methods[policy] = {"variant_id": choice["variant_id"], "edits": len(per_edit)} | {
                f"mean_{key}": sum(row[key] for row in per_edit.values()) / len(per_edit) for key in COSTS
            } | {f"total_{key}": sum(row[key] for row in per_edit.values()) for key in COSTS[:-1]}
        anchored, positional = rows[name]["content_anchored"], rows[name]["long_late"]
        contrast = {}
        for key in ("refreshed_input_tokens", "rewritten_vectors", "encoder_calls", "downstream_rewrites",
                    "total_seconds"):
            paired = source_paired_bootstrap(anchored, positional, key, replicates=RESAMPLES, seed=0)
            deltas = [anchored[e][key] - positional[e][key] for e in anchored]
            contrast[key] = (paired or {}) | {
                "saving_percent": 100 * (1 - methods["content_anchored"][f"mean_{key}"]
                                         / methods["long_late"][f"mean_{key}"])
                if methods["long_late"][f"mean_{key}"] else None,
                "lower_same_higher": [sum(d < 0 for d in deltas), sum(d == 0 for d in deltas),
                                      sum(d > 0 for d in deltas)],
            }
        summary[name] = {"methods": methods, "content_anchored_minus_long_late": contrast}
    return summary


def checks(documents: dict) -> dict:
    updates = verified = noops = 0
    max_error = 0.0
    prefix = {}
    for saved in documents.values():
        for results in saved["caps"].values():
            for history in results.values():
                for operation, methods in history["events"].items():
                    for policy, row in methods.items():
                        updates += 1
                        noops += operation.startswith("noop")
                        if row["max_rebuild_error"] is not None:
                            verified += 1
                            max_error = max(max_error, row["max_rebuild_error"])
                        if operation == "title_prefix":
                            key = history["variant_ids"][policy]
                            total = prefix.setdefault(key, dict.fromkeys(
                                ("refreshed_input_tokens", "rewritten_vectors", "encoder_calls"), 0))
                            for name in total:
                                total[name] += row[name]
    return {"updates": updates, "noop_updates_with_zero_work": noops, "rebuild_verified_updates": verified,
            "max_abs_rebuild_error": max_error, "tolerance": {"atol": 1e-6, "rtol": 1e-5},
            "title_prefix_control_totals": prefix}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--native", type=Path, required=True, help="prepare_conteb.py export with --split test")
    parser.add_argument("--summary", type=Path, default=DEVELOPMENT_SUMMARY, help="MLDR development comparison.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--limit-docs", type=int, help="Smoke/timing run on the first N documents only")
    parser.add_argument("--verify-docs", type=int, default=10, help="Documents checked against fresh rebuilds")
    args = parser.parse_args()
    output = args.out_dir
    if (output / "summary.json").exists():
        parser.error(f"Completed run already exists in {output}. Use a new output directory.")
    if args.verify_docs < 0:
        parser.error("--verify-docs must be non-negative")

    summary = read_json(args.summary)
    profiles, variants = plan_from_summary(summary)
    jobs = schedule(profiles)
    pinned = summary["provenance"]["encoder"]
    device = args.device or pick_device()
    torch.manual_seed(0)
    encoder = Encoder(pinned["model"], device=device, max_length=pinned["max_length"],
                      model_revision=pinned["model_revision"], tokenizer_revision=pinned["tokenizer_revision"])
    if encoder_provenance(encoder) != pinned:
        raise ValueError("Encoder or tokenizer differs from the one used for development selection")
    dataset = prepare_native(encoder, load_native(args.native), limit_docs=args.limit_docs)
    check_transfer_data(dataset)
    sequences, excluded = choose_sequences(encoder, dataset)
    if not sequences:
        raise ValueError("No eligible edits")
    sample = verification_sample(dataset, list(sequences), args.verify_docs)

    run_info = {
        "phase": "transfer-updates",
        "scope": "smoke" if args.limit_docs is not None else "transfer",
        "source": read_json(args.native)["source"],
        "dataset": dataset.dataset,
        "coverage": dataset.coverage,
        "fingerprints": dataset.fingerprints,
        "development_selection": {
            "summary": str(args.summary.resolve().relative_to(PROJECT)) if args.summary.resolve().is_relative_to(PROJECT) else str(args.summary),
            "profiles": profiles,
        },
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
        "sources": {
            path.name: sha256_file(path)
            for path in [*sorted((PROJECT / "latechunk").glob("*.py")), Path(__file__).resolve(),
                         PROJECT / "scripts/run_mldr_edits.py", PROJECT / "scripts/run_study_edits.py",
                         PROJECT / "scripts/run_covid_qa_transfer.py"]
        },
        "encoder": encoder_provenance(encoder),
        "runtime": runtime_provenance(encoder),
        "device": device,
        "max_attention_cells": ATTENTION_CELLS,
        "replicates": RESAMPLES,
        "seed": 0,
    }
    run_info = json.loads(json.dumps(run_info))  # Tuples become lists, as they do when run.json is read back.
    run_id = fingerprint(run_info)
    run_path = output / "run.json"
    if run_path.exists() and read_json(run_path) != run_info:
        raise ValueError("Existing results have a different run identity; use a new --out-dir")
    if not run_path.exists():
        atomic_json(run_path, run_info)
    print(f"{dataset.dataset}: {len(sequences)} documents with edits ({len(excluded)} excluded), "
          f"{len(sample)} rebuild-verified, {len(variants)} settings on {device}", flush=True)

    lookup = {doc.doc_id: doc for doc in dataset.documents}
    documents = {}
    meter = MeasuredForwards(encoder, ATTENTION_CELLS)
    meter.install()
    try:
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
                configs = {policy: variants[key][1] for policy, key in plan.items()}
                references = {}
                caps[cap] = {}
                for position, seq in histories.items():
                    record = sequence_record(encoder, doc, seq, configs, meter, references,
                                             verify=verify, trials=TRIALS)
                    replacement, inserted, snapshots = seq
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
            # Release cached device blocks. Varying sequence shapes otherwise grow the MPS cache until it swaps.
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

    if set(POLICIES) != set(profiles["overall"]):
        raise ValueError("Missing policy in the overall profile")
    result = {"status": "complete", "run_identity": run_id, "checks": checks(documents),
              "profiles": summarize(documents, profiles)}
    atomic_json(output / "summary.json", result)
    for name, data in result["profiles"].items():
        print(f"\n[{name}] mean per body edit")
        for policy, row in data["methods"].items():
            print(f"  {row['variant_id']:38s} tokens={row['mean_refreshed_input_tokens']:9.1f} "
                  f"writes={row['mean_rewritten_vectors']:6.2f} calls={row['mean_encoder_calls']:5.2f} "
                  f"downstream={row['mean_downstream_rewrites']:6.2f} s={row['mean_total_seconds']:.3f}")
        tokens = data["content_anchored_minus_long_late"]["refreshed_input_tokens"]
        print(f"  CA - LL tokens {tokens['estimate']:.1f} {tokens['interval_95']} saving {tokens['saving_percent']:.1f}%")
    print(f"\nChecks: {result['checks']['updates']} updates, {result['checks']['rebuild_verified_updates']} "
          f"rebuild-verified, max error {result['checks']['max_abs_rebuild_error']:.2e}")
    print(f"Saved {output / 'summary.json'}")


if __name__ == "__main__":
    main()
