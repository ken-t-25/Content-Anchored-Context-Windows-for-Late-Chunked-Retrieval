"""Run after human inspection of each received submission, from the Main worktree."""
import argparse
import contextlib
import io
import subprocess
import sys

from audit_replays import RD, HERE, bon, read, write_once, verify_worker, audit, require


def rerun(code):
    role = bon.seat(RD,code)
    unit = role / "submission"
    cmd = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
           "--tb=short", str(unit.relative_to(bon.ROOT))]
    p = subprocess.run(cmd, cwd=bon.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(code, p.stdout.decode("utf-8",errors="replace").strip(),flush=True)
    p.check_returncode()
    output = HERE/"raw"/"checks"/(code+".log")
    if not output.is_file():
        write_once(output, p.stdout)
    require(bon.candidate_id(RD,code)==read(role/"artifacts/final/metrics.json")["submission"],
            "Different submission")
    if not (role/"artifacts/main-check/metrics.json").exists():
        with contextlib.redirect_stdout(io.StringIO()):
            bon.trial(RD,code,"main-check")
    n = verify_worker(code)
    print(code, n, "files. Matched worker summary and decompressed rankings.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seats",nargs="+")
    args = parser.parse_args()
    bon.main_only()
    bon.check_rules(RD)
    for seat in args.seats:
        rerun(seat)
    audit("explore", args.seats)
