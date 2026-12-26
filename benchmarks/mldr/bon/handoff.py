"""Bind a clean linked Git worktree to one role. Main imports only that role's files."""
import json
import subprocess
from pathlib import Path

from panel import HERE, ROOT, PRIVATE, digest, pretty, require, write_once


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", "-C", str(root), *args],
        encoding="utf-8").strip("\r\n")


def common(root):
    return Path(git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve()


def safe(path, root):
    require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), f"Unsafe path {path}")
    return path


def handoff(rd, seat, dest, action):
    require(dest.is_dir() and dest != ROOT and Path(git(dest,"rev-parse","--show-toplevel")).resolve() == dest,
            "Choose a separate existing Git worktree root")
    require(common(ROOT) == common(dest), "Unrelated Git repository")
    subtree = dest/HERE.relative_to(ROOT)
    workseat = dest/seat.relative_to(ROOT)
    identity = dict(round=rd.name, agent=seat.name, base=git(ROOT,"rev-parse","HEAD"))
    require(git(dest,"rev-parse","HEAD") == identity["base"], "Use the same base commit, collect before committing")
    # Allow an uncommitted framework to be used in a fresh worktree. Never overwrite a different file.
    shared = [ROOT/"AGENTS.md", ROOT/"BEST_OF_N.md", HERE/".gitignore", HERE/"bon.py",
              HERE/"panel.py", HERE/"evaluate.py", HERE/"split-v1.json",
              rd/"rules.json", rd/"ROUND.md", rd/"plan.json", rd/"DOD.md", rd/"RETURN_TEMPLATE.md",
              seat/"AGENTS.md"]
    role_file = subtree/"ASSIGNMENT.md"
    worker = subtree/"private/worker.json"
    receipt = rd/"runtime"/(seat.name+".json")
    binding = dict(**identity, worktree=str(dest))
    if action == "bind":
        require(not git(dest, "status", "--porcelain", "--untracked-files=all"), "Worker must be clean")
        require(not receipt.exists() and not worker.exists() and not role_file.exists()
                and not (subtree/"private").exists(), "Use a fresh, unassigned worktree")
        for f in shared:
            copy = safe(dest/f.relative_to(ROOT), dest)
            require(not copy.exists() or copy.read_bytes()==f.read_bytes(), f"Conflicting file {f.name}")
        for f in shared:
            write_once(dest/f.relative_to(ROOT), f.read_bytes())
        write_once(safe(worker, dest), pretty(identity))
        write_once(safe(subtree/"private/explore.jsonl.gz",dest), (PRIVATE/"explore.jsonl.gz").read_bytes())
        write_once(safe(role_file,dest), (seat/"AGENTS.md").read_bytes())
        # Main can tick the live round checklist while a worker retains its dispatch copy.
        write_once(receipt, pretty(dict(binding, dod=digest((rd/"DOD.md").read_bytes()))))
        print("Bound", dest, rd.name, seat.name, "Explore only")
        return
    dispatched = json.loads(receipt.read_bytes())
    initial_dod = dispatched.pop("dod")
    require(action=="collect" and dispatched==binding and
            json.loads(worker.read_bytes())==identity, "Worktree does not match dispatch")
    allowed = {f.relative_to(ROOT).as_posix() for f in shared}
    for f in shared:
        expected = initial_dod if f == rd/"DOD.md" else digest(f.read_bytes())
        require(expected==digest(safe(dest/f.relative_to(ROOT),dest).read_bytes()), f"Changed shared file {f.name}")
    require(role_file.read_bytes()==(seat/"AGENTS.md").read_bytes() and
            (subtree/"private/explore.jsonl.gz").read_bytes()==(PRIVATE/"explore.jsonl.gz").read_bytes(),
            "Task or exploration input changed")
    prefix = seat.relative_to(ROOT).as_posix()+"/"
    status = git(dest,"status","--porcelain=v1","--untracked-files=all","-z")
    for item in status.split("\0"):
        if item:
            name = item[3:]
            require(name in allowed or name == prefix+"RETURN.md" or name.startswith(prefix+"submission/"),
                    f"Out-of-scope change: {item}")
    require((workseat/"RETURN.md").is_file(), "Missing worker report")
    incoming = []
    for rel in ("RETURN.md","submission","artifacts"):
        item = workseat/rel
        if not item.exists():
            continue
        safe(item, workseat)
        for f in ([item] if item.is_file() else item.rglob("*")):
            safe(f,workseat)
            if f.is_file() and "__pycache__" not in f.parts and ".pytest_cache" not in f.parts:
                target = safe(seat/f.relative_to(workseat),seat)
                require(not target.exists() or target.read_bytes()==f.read_bytes(), f"Conflict: {target}")
                incoming.append((f,target))
    for f, target in incoming:
        write_once(target, f.read_bytes())
    write_once(rd/"runtime"/(seat.name+"-received.json"),
               pretty({p.relative_to(seat).as_posix():digest(p.read_bytes()) for _,p in sorted(incoming)}))
    print("Collected", len(incoming), "files. No candidate code was executed.")
