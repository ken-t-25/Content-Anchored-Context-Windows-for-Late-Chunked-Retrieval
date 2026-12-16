"""Package and verify a paused Colab MLDR Development checkpoint without running inference."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile


RUN_PREFIX = "results/mldr-development-colab-gpu/"
RUN_FILES = (
    "run.json", "progress.json", "comparison.json", "REPORT.md", "RUN.md",
    "query-embeddings.pt", "query-timing.json", "resource-preflight.json", "full-sweep.log",
)
PAUSED_OR_COMPLETE = {"paused_at_checkpoint", "complete"}


def verify_archive(path: Path) -> dict:
    with ZipFile(path) as archive:
        names = archive.namelist()
        members = set(names)
        if len(names) != len(members):
            raise ValueError("Backup contains duplicate file names")
        bad_file = archive.testzip()
        if bad_file:
            raise ValueError(f"Backup CRC check failed for {bad_file}")

        run = json.loads(archive.read(RUN_PREFIX + "run.json"))
        state = json.loads(archive.read(RUN_PREFIX + "progress.json"))
        if run["schema"] != "latechunk.mldr.development.v1" or run["dataset"]["split"] != "train":
            raise ValueError("Expected the MLDR Development training run")
        if run["environment"]["device"] != "cuda":
            raise ValueError("Expected a CUDA run")
        canonical = json.dumps(run, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        run_identity = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if any(name.startswith("source/") for name in names):
            for source, expected_sha in run["sources"].items():
                actual_sha = hashlib.sha256(archive.read(f"source/{source}")).hexdigest()
                if actual_sha != expected_sha:
                    raise ValueError(f"Backup source differs from the run manifest: {source}")
            archive.getinfo("source/scripts/prepare_conteb.py")

        variants = {variant["variant_id"] for variant in run["planned_variants"]}
        total = state["variants_total"]
        if len(variants) != total:
            raise ValueError("The checkpoint and run manifest disagree on the number of variants")

        completed = set()
        query_count = run["coverage"]["eligible_queries"]
        for variant_id in sorted(variants):
            member = f"{RUN_PREFIX}variants/{variant_id}/result.json"
            if member not in members:
                continue
            result = json.loads(archive.read(member))
            if (result["status"] != "complete" or result["variant_id"] != variant_id
                    or result["run_identity"] != run_identity or len(result["per_query"]) != query_count):
                raise ValueError(f"Invalid or incomplete per-query results for {variant_id}")
            completed.add(variant_id)
        if len(completed) != state["variants_complete"]:
            raise ValueError("Backup is missing results recorded as complete in progress.json")

        active_variant = state.get("variant_id")
        shards = state.get("shards_complete", 0)
        if state["status"] == "complete":
            if len(completed) != total:
                raise ValueError("Complete checkpoint does not contain all results")
        else:
            if active_variant not in variants - completed or not 0 < shards <= state["shards_total"]:
                raise ValueError("Invalid active variant or shard count")
            prefix = f"{RUN_PREFIX}variants/{active_variant}/"
            expected = {f"{prefix}shard-{i:05d}.pt" for i in range(shards)}
            actual = {name for name in members if name.startswith(prefix + "shard-") and name.endswith(".pt")}
            if actual != expected:
                raise ValueError(f"Backup does not contain exactly the {shards} committed shards for {active_variant}")

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "archive": str(path), "sha256": digest.hexdigest(), "completed": len(completed), "total": total,
        "active_variant": active_variant, "active_shards": shards, "queries_per_result": query_count,
    }


def pack_checkpoint(run_dir: Path, output_dir: Path, source_root: Path = None) -> dict:
    progress = run_dir / "progress.json"
    progress_before = progress.read_bytes()
    state = json.loads(progress_before)
    if state["status"] not in PAUSED_OR_COMPLETE:
        raise ValueError("Wait for the runner to pause or finish before packing its checkpoint")

    files = [run_dir / name for name in RUN_FILES if (run_dir / name).is_file()]
    files.extend(sorted((run_dir / "variants").glob("*/result.json")))
    if state["status"] == "paused_at_checkpoint":
        active = run_dir / "variants" / state["variant_id"]
        files.extend(active / f"shard-{i:05d}.pt" for i in range(state["shards_complete"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = output_dir / f"mldr-checkpoint-{stamp}-{uuid4().hex[:8]}.zip"
    with TemporaryDirectory(dir=output_dir) as staging_dir:
        staging = Path(staging_dir) / destination.name
        with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for path in files:
                archive.write(path, RUN_PREFIX + path.relative_to(run_dir).as_posix())
            if source_root is not None:
                run = json.loads((run_dir / "run.json").read_bytes())
                for source in sorted(set(run["sources"]) | {"scripts/prepare_conteb.py"}):
                    archive.write(source_root / source, f"source/{source}")
        if progress.read_bytes() != progress_before:
            raise ValueError("The runner advanced while the backup was being packed")
        summary = verify_archive(staging)
        staging.rename(destination)
    return dict(summary, archive=str(destination))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    pack = actions.add_parser("pack")
    pack.add_argument("run_dir", type=Path)
    pack.add_argument("output_dir", type=Path)
    pack.add_argument("--source-root", type=Path, help="Include the original runner and data-preparation code")
    verify = actions.add_parser("verify")
    verify.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        report = (pack_checkpoint(args.run_dir, args.output_dir, args.source_root) if args.action == "pack"
                  else verify_archive(args.archive))
    except (BadZipFile, KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Checkpoint backup failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
