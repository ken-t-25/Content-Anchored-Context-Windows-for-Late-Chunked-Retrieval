"""GPU-only, checkpointed MLDR update study for the frozen Phase 1 profiles."""

from __future__ import annotations

import argparse
import sys
from copy import copy
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latechunk.anchored import is_anchor
from latechunk.development_checkpoint import MeasuredForwards
from latechunk.development_data import atomic_json, read_json, sha256_file
from latechunk.encoding import Encoder
from latechunk.study_data import fingerprint, load_native, prepare_native
from latechunk.study_experiment import encoder_provenance, runtime_provenance, validate_phase
from scripts.pilot_anchored import _as_document
from scripts.run_mldr_heldout import ATTENTION_CELLS, TEST_SOURCE, frozen_plan
from scripts.run_study_edits import _sequences, run_sequence

POSITIONS = ("early", "middle", "late")
CAPS = ("4096", "1024", "2048")
TRIALS = 2


def schedule(profiles, variants):
    """Execute identical baselines only once. Overall is assembled by frozen ID."""
    ids = {name: {p: choice["variant_id"] for p, choice in f["development_selection"]["selected"].items()}
           for name, f in profiles.items()}
    seen, jobs = set(), {}
    for cap in CAPS:
        jobs[cap] = {p: key for p, key in ids["cap" + cap].items() if key not in seen}
        seen.update(jobs[cap].values())
        if not {"sticky", "long_late", "content_anchored"} <= jobs[cap].keys():
            raise ValueError("Missing context-dependent policy")
    if seen != variants.keys() or len(seen) != 15:
        raise ValueError("The matched-cap plan does not cover all frozen settings")
    return ids, jobs


class AuditUpdates:
    """Replay each warmed update on the same prior state and count physical GPU calls."""

    def __init__(self, meter, trials=TRIALS):
        if trials < 1:
            raise ValueError("Require at least one trial")
        self.meter = meter
        self.trials = trials
        self.rows = {}

    def __call__(self, operation, method, state, change):
        previous = dict(state.vectors)
        prior_inputs = dict(state._outputs)
        # All four refresh implementations construct new dictionaries on commit.
        # Shallow copies share only the immutable pre-update data and the same encoder.
        targets = [state, *[copy(state) for _ in range(self.trials - 1)]]
        trials = []
        for target in targets:
            if (set(target.vectors) != previous.keys()
                    or any(target.vectors[k] is not v for k, v in previous.items())
                    or set(target._outputs) != prior_inputs.keys()
                    or any(target._outputs[k] is not v for k, v in prior_inputs.items())):
                raise AssertionError("Replay did not start from the original cache")
            self.meter.reset()
            stats = change(target)
            actual = self.meter.statistics
            if (stats.refreshed_groups, stats.refreshed_input_tokens) != (actual["encoding_groups"], actual["input_tokens"]):
                raise AssertionError("Refresh statistics disagree with actual forward inputs")
            outputs = target._outputs
            reused = set(outputs) & prior_inputs.keys()
            pending = set(outputs) - prior_inputs.keys()
            if (any(outputs[k] is not prior_inputs[k] for k in reused)
                    or len(pending) != stats.refreshed_groups
                    or sum(map(len, pending)) != stats.refreshed_input_tokens):
                raise AssertionError("Unexpected input cache reuse")
            changed = [k for k, v in target.vectors.items() if previous.get(k) is not v]
            removed = set(previous) - target.vectors.keys()
            if len(changed) != stats.rewritten_vectors or len(removed) != stats.removed_vectors:
                raise AssertionError("Vector writes disagree with the actual changed IDs")
            measured = replace(stats, encoder_calls=actual["encoder_calls"])
            timing = {k: v for k, v in asdict(measured).items() if k.endswith("_seconds")}
            stable = {k: v for k, v in asdict(measured).items() if k not in timing}
            stable.update(logical_batches=stats.encoder_calls, reused_inputs=len(reused),
                          padded_tokens=actual["padded_input_tokens"], max_input=actual["max_padded_length"],
                          changed_ids=sorted(changed), removed_ids=sorted(removed))
            if not trials:
                first, details = measured, stable
            else:
                if details != stable or state.vectors.keys() != target.vectors.keys():
                    raise AssertionError("Replay changed the update footprint")
                if getattr(state, "group_map", None) != getattr(target, "group_map", None):
                    raise AssertionError("Replay changed the partition")
                keys = sorted(state.vectors)
                torch.testing.assert_close(torch.stack([state.vectors[k] for k in keys]),
                                           torch.stack([target.vectors[k] for k in keys]), rtol=0, atol=0)
            trials.append(timing)
        self.rows[operation, method] = details | {"timing_trials": trials}
        return first


def sequence_record(encoder, doc, seq, configs, meter, references, *, verify=True, trials=TRIALS):
    audit = AuditUpdates(meter, trials)
    data = run_sequence(encoder, doc, seq, configs, measure=audit, fresh_references=references, verify=verify)
    replacement, inserted, snapshots = seq
    if replacement.token_ids == inserted.token_ids or len(inserted.token_ids) != len(replacement.token_ids):
        raise AssertionError("Expected a token-changing equal-length replacement")
    data.update(replacement_text=replacement.text, inserted_text_source_id=replacement.chunk_id,
                replacement_anchor=is_anchor(replacement.text, configs["content_anchored"].anchor_k),
                snapshot_hashes={op: fingerprint([(c.chunk_id, c.text, c.token_ids) for c in chunks])
                                 for op, chunks in snapshots.items()})
    # Initial layouts are structural metadata only. Exclude build timings and logical calls.
    data["initial_layouts"] = {k: v["group_map"] for k, v in data.pop("initial_build").items() if "group_map" in v}
    for op, methods in data["events"].items():
        if methods.keys() != configs.keys():
            raise AssertionError("Missing policy")
        for method, row in methods.items():
            row.update(audit.rows[op, method])
            if row["max_input"] > (encoder.max_length if method == "late" else configs[method].context_cap):
                raise AssertionError("Unexpected oversize input in this test corpus")
    return data


def choose_sequences(encoder, dataset):
    accepted, excluded = {}, {}
    for doc in dataset.documents:
        try:
            if len(doc.chunks) < 4:
                raise ValueError("Fewer than four native chunks")
            sequences = _sequences(encoder, doc.chunks, POSITIONS)
            for _, _, snapshots in sequences.values():
                for chunks in snapshots.values():
                    edited = _as_document(encoder.tokenizer, doc.doc_id, chunks)
                    if len(edited.input_ids) > encoder.max_length:
                        raise ValueError("An edited snapshot exceeds the model limit")
            accepted[doc.doc_id] = sequences
        except ValueError as exc:
            excluded[doc.doc_id] = str(exc)
    return accepted, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--frozen-dir", required=True, type=Path)
    parser.add_argument("--phase1-run", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.out_dir
    if (out / "complete.json").exists():
        parser.error("Completed study already exists")
    if not torch.cuda.is_available():
        raise RuntimeError("This study requires CUDA")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    profiles, variants = frozen_plan(args.frozen_dir)
    ids, jobs = schedule(profiles, variants)
    phase1 = read_json(args.phase1_run)
    if read_json(args.native)["source"] != TEST_SOURCE or phase1["source"] != TEST_SOURCE:
        raise ValueError("Wrong source for Phase 2")
    for key, sha in phase1["frozen_files"].items():
        if sha256_file(args.frozen_dir / f"frozen-{key}.json") != sha:
            raise ValueError("Frozen profile differs from Phase 1")
    cfg = profiles["overall"]["encoder_settings"]
    encoder = Encoder(cfg["model"], device="cuda", max_length=cfg["max_length"],
                      model_revision=cfg["model_revision"], tokenizer_revision=cfg["tokenizer_revision"])
    dataset = prepare_native(encoder, load_native(args.native))
    if dataset.fingerprints != phase1["fingerprints"] or dataset.coverage != phase1["coverage"]:
        raise ValueError("Dataset differs from Phase 1")
    for f in profiles.values():
        validate_phase("held-out", dataset, f, encoder)
    sequences, excluded = choose_sequences(encoder, dataset)
    if not sequences:
        raise ValueError("No eligible edits")
    lookup = {doc.doc_id: doc for doc in dataset.documents}
    root = Path(__file__).resolve().parents[1]
    sources = [*sorted((root / "latechunk").glob("*.py")), *sorted((root / "scripts").glob("*.py"))]
    run = dict(phase="held-out-edits", dataset=dataset.dataset, split=dataset.split, source=TEST_SOURCE,
               coverage=dataset.coverage, fingerprints=dataset.fingerprints, phase1_identity=fingerprint(phase1),
               frozen_files=phase1["frozen_files"], profiles=ids, jobs=jobs, positions=POSITIONS,
               settings={k: asdict(v) for k, (_, v) in variants.items()}, encoder=encoder_provenance(encoder),
               runtime=runtime_provenance(encoder), gpu=torch.cuda.get_device_name(), dtype=str(encoder.model.dtype),
               max_attention_cells=ATTENTION_CELLS, seed=0, trials=TRIALS, documents=list(sequences),
               exclusions=excluded, sources={str(p.relative_to(root)): sha256_file(p) for p in sources})
    run_id = fingerprint(run)
    run_file = out / "run.json"
    if run_file.exists():
        if fingerprint(read_json(run_file)) != run_id:
            raise ValueError("Resume identity changed")
    else:
        atomic_json(run_file, run)
    print("MLDR edits", len(sequences), "eligible", len(excluded), "excluded", run["gpu"], run_id, flush=True)
    meter = MeasuredForwards(encoder, ATTENTION_CELLS)
    meter.install()
    try:
        probe = encoder.tokenizer("Check the unpadded attention path.")["input_ids"]
        reference = meter.original([probe])[0]
        meter.use_zero_mask_fast_path()
        torch.testing.assert_close(meter([probe])[0], reference, atol=1e-6, rtol=1e-5)
        receipts = {}
        for number, (doc_id, histories) in enumerate(sequences.items(), 1):
            dest = out / "documents" / f"{number:03d}.json"
            if dest.exists():
                saved = read_json(dest)
                if saved["identity"] != run_id or saved["doc_id"] != doc_id or saved["status"] != "verified":
                    raise ValueError(f"Incompatible checkpoint {number}")
                receipts[dest.name] = sha256_file(dest)
                continue
            doc = lookup[doc_id]
            results = {}
            for cap, plan in jobs.items():
                configs = {method: variants[key][1] for method, key in plan.items()}
                refs = {}
                results[cap] = {}
                for position, seq in histories.items():
                    results[cap][position] = sequence_record(encoder, doc, seq, configs, meter, refs)
                refs.clear()
            doc_data = dict(identity=run_id, doc_id=doc_id, status="verified", caps=results,
                            chunks=[dict(id=c.chunk_id, tokens=len(c.token_ids), anchor=is_anchor(c.text, 8))
                                    for c in doc.chunks], wrapped_tokens=len(doc.chunked.input_ids))
            atomic_json(dest, doc_data)
            receipts[dest.name] = sha256_file(dest)
            print(f"VERIFIED {number}/{len(sequences)} source={doc_id}", flush=True)
    finally:
        meter.close()
    atomic_json(out / "complete.json", {"identity": run_id, "files": receipts, "status": "verified"})
    print("MLDR EDITS COMPLETE", len(receipts), flush=True)


if __name__ == "__main__":
    main()
