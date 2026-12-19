"""Create the immutable MLDR train panels from the prior GPU score archive."""
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIVATE = HERE / "private"
LOCK = HERE / "split-v1.json"
PREFIX = "csc2508/bon/source/v1/"
PARTS = ("explore", "validation", "confirmation")
ARCHIVE = ROOT / "results/research-integration/mldr-neighbor-validation-20261218"
INDEX = ARCHIVE.parent / "mldr-development/data-index.json"
INDEX_HASH = "56f2b83ada9545936df3211b4f6ee9be2eee11d24eb67a460c8ca90dab0a1b25"
CATALOG_HASH = "c83e33869db8472290862b2616de88bd0a4547db88f189f87e8acb81fef7ccd8"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def pretty(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def write_once(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"Refusing to change {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def partition(pairs):
    """Largest remainders on *sources*, independent of query order, grades and scores."""
    pairs = list(pairs)
    require(len({q for q, _ in pairs}) == len(pairs), "Duplicate query ID")
    require(all(q and s for q, s in pairs), "Missing query or source")
    ordered = sorted({s for _, s in pairs}, key=lambda s: (digest((PREFIX+s).encode()), s))
    quotas = [len(ordered) * p for p in (60, 20, 20)]
    counts = [n // 100 for n in quotas]
    for i in sorted(range(3), key=lambda j: -(quotas[j] % 100))[:len(ordered)-sum(counts)]:
        counts[i] += 1
    require(min(counts) > 0, "Need sources in all three parts")
    labels = [part for part, n in zip(PARTS, counts) for _ in range(n)]
    return dict(zip(ordered, labels, strict=True))


def checked(path, expected):
    value = path.read_bytes()
    require(digest(value) == expected, f"Archive digest mismatch for {path}")
    return value


def archive_rows():
    # Use only score blocks from MLDR train. No external data or inference is needed.
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from latechunk.encoding import _local_window_bounds

    manifest = checked(ARCHIVE/"checksums.csv", CATALOG_HASH)
    catalog = {r["path"]: r["sha256"] for r in csv.DictReader(io.StringIO(manifest.decode()))}

    def read(name):
        return checked(ARCHIVE/name, catalog[name])

    idx = json.loads(checked(INDEX, INDEX_HASH))
    protocol = json.loads(read("protocol.json"))
    require(idx["split"] == idx["source"]["split"] == "train" and
            idx["source"] == protocol["source"] and idx["fingerprints"] == protocol["fingerprints"],
            "Wrong data or split")
    with zipfile.ZipFile(io.BytesIO(read("mldr-panel.zip"))) as z:
        p = json.loads(z.read("input.json"))
        raw_tokens = z.read("tokens.bin")
    require(p["split"] == "train" and p["encoder"] == protocol["encoder"] and
            p["protocol"] == protocol["protocol"] and protocol["sha256"] == catalog["mldr-panel.zip"],
            "Panel metadata mismatch")
    ids = [row[0] for row in p["rows"]]
    require(len(ids) == len(set(ids)) == 7326 and digest(json.dumps(ids).encode()) == protocol["ids"],
            "Unexpected panel membership")
    queries = {q["query_id"]: q for q in idx["queries"]}
    loc = {c: (d, j) for d in idx["documents"] for j, c in enumerate(d["chunk_ids"])}
    require(len(loc) == 219987 and len(queries) == 8606, "Unexpected corpus")
    sizes = dict(zip(p["ids"], p["sizes"], strict=True))
    order = {c: i for i, c in enumerate(sizes)}
    pieces = {}
    offset = 0
    for c, n in sizes.items():
        pieces[c] = raw_tokens[offset:offset + n * 2]
        offset += n * 2
    require(offset == len(raw_tokens), "Token count mismatch")
    near = p["neighborhoods"]
    windows = {}
    for c, group in near.items():
        d, j = loc[c]
        require(group == d["chunk_ids"][max(0, j-1):j+2], "Wrong neighbors")
        lo, hi = _local_window_bounds(d["spans"], j, 1, 1022)
        seq = b"".join(pieces[k] for k in group
                       if lo <= d["spans"][loc[k][1]][0] and d["spans"][loc[k][1]][1] <= hi)
        require(0 < len(seq) == 2*(hi-lo) <= 2044, "Window accounting failed")
        windows[c] = (digest(seq), hi-lo+2)

    for start in range(0, len(ids), 512):
        rows = p["rows"][start:start+512]
        pools = [sorted({c for seed in seeds for c in near[seed]}, key=order.get)
                 for _, _, seeds in rows]
        flat = [c for pool in pools for c in pool]
        with np.load(io.BytesIO(read(f"blocks/main{start:04d}.npz")), allow_pickle=False) as z:
            require(z["panel"].item() == protocol["sha256"] and
                    z["script"].item() == catalog["scripts/validation_gpu.py"] and
                    z["qids"].tolist() == ids[start:start+512] and
                    z["lengths"].tolist() == list(map(len, pools)) and
                    z["order"].item() == digest(json.dumps(flat, separators=(",", ":")).encode()),
                    f"Score alignment failed at {start}")
            raw, local = z["raw"].tolist(), z["local"].tolist()
        require(len(raw) == len(local) == len(flat), "Incomplete scores")
        pos = 0
        for (qid, text, seeds), pool in zip(rows, pools, strict=True):
            q = queries[qid]
            gold, = q["relevance"]
            require(q["text"] == text and q["relevance"][gold] == 1 and
                    loc[gold][0]["doc_id"] == q["source_doc_id"] and len(set(seeds)) == len(seeds) == 10,
                    f"Invalid identity for {qid}")
            end = pos + len(pool)
            # JSON preserves corpus order for breaking ties. IDs and gold stay outside x.
            x = dict(text=text, seeds=seeds, near={s: near[s] for s in seeds},
                     raw=dict(zip(pool, raw[pos:end])), tokens={c: windows[c][1] for c in pool})
            yield dict(qid=qid, source=q["source_doc_id"], gold=gold, x=x,
                       local=dict(zip(pool, local[pos:end])), signatures={c: windows[c][0] for c in pool})
            pos = end


def build():
    require(not (HERE/"ASSIGNMENT.md").exists(), "Main worktree only")
    require(not (HERE/"private/worker.json").exists(), "Main worktree only")
    # Read only identities to choose membership. Never stratify by a measured outcome.
    idx = json.loads(checked(INDEX, INDEX_HASH))
    require(idx["split"] == idx["source"]["split"] == "train", "MLDR train only")
    eligible = sorted(idx["queries"], key=lambda q: digest(("gap-gate-v1/"+q["source_doc_id"]).encode()))
    pairs = [(q["query_id"], q["source_doc_id"]) for q in eligible[256+1024:]]
    assignment = partition(pairs)
    require(len(assignment) == len(pairs) == 7326 and
            not set(assignment).intersection(q["source_doc_id"] for q in eligible[:1280]),
            "Pilot overlap or unexpected population")
    del idx, eligible
    manifest = dict(version=1, prefix=PREFIX, proportions=[60, 20, 20], unit="source_doc_id",
                    upstream="MLDR train", previously_seen=True, excluded=dict(calibration=256, pilot=1024),
                    index_sha256=INDEX_HASH, archive_sha256=CATALOG_HASH, parts={})
    members = defaultdict(list)
    hashes = {k: hashlib.sha256() for k in PARTS}
    PRIVATE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
        paths = {k: Path(tmp)/(k+".jsonl.gz") for k in PARTS}
        from contextlib import ExitStack
        with ExitStack() as stack:
            out = {k: stack.enter_context(gzip.open(p, "wb", compresslevel=3)) for k,p in paths.items()}
            for row, pair in zip(archive_rows(), pairs, strict=True):
                require((row["qid"], row["source"]) == pair, "Population order differs")
                part = assignment[pair[1]]
                members[part].append(pair)
                data = encode(row)
                hashes[part].update(data)
                out[part].write(data)
        for k, items in members.items():
            manifest["parts"][k] = dict(sources=len(set(s for _,s in items)), queries=len(items),
                membership_sha256=digest(encode(sorted(items))), rows_sha256=hashes[k].hexdigest())
        write_once(LOCK, pretty(manifest))
        write_once(PRIVATE/"membership.csv", ("qid,source,part\n"+"".join(
            f"{q},{s},{assignment[s]}\n" for q,s in pairs)).encode())
        for k, path in paths.items():
            target = PRIVATE/path.name
            if target.exists():
                require(digest(gzip.decompress(target.read_bytes())) == hashes[k].hexdigest(),
                        f"Existing private panel has changed: {k}")
            else:
                os.rename(path, target)
    print("Locked", {k: len(v) for k,v in members.items()}, digest(LOCK.read_bytes()))


def load_part(part):
    require(part in PARTS, "Unknown panel")
    if (HERE/"ASSIGNMENT.md").exists() or (PRIVATE/"worker.json").exists():
        require(part == "explore", "Worker may only access explore")
    spec = json.loads(LOCK.read_bytes())["parts"][part]
    raw = gzip.decompress((PRIVATE/(part+".jsonl.gz")).read_bytes())
    require(digest(raw) == spec["rows_sha256"], "Panel changed")
    records = [json.loads(line) for line in raw.splitlines()]
    pairs = [(r["qid"], r["source"]) for r in records]
    require(len(records) == spec["queries"] and len(set(q for q,_ in pairs)) == len(pairs)
            and digest(encode(sorted(pairs))) == spec["membership_sha256"], "Misaligned panel")
    return records


if __name__ == "__main__":
    build()
