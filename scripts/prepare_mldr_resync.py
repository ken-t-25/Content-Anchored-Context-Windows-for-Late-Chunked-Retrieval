"""Build an inference-free, deterministic MLDR train workload for the resynchronization study."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.calibrate_mldr_lengths import encoded, save, sha
from scripts.pilot_anchored import _replacement
from latechunk.anchored import AnchoredChunk
from latechunk.study_data import fingerprint

INDEX = "56f2b83ada9545936df3211b4f6ee9be2eee11d24eb67a460c8ca90dab0a1b25"
N = 60


def prepare(index, source, frozen, tokenizer, out):
    assert __debug__ and sha(index.read_bytes()) == INDEX
    meta = json.loads(index.read_bytes())
    plan = json.loads(frozen.read_bytes())
    assert plan["development_fingerprints"] == meta["fingerprints"]
    choice = plan["policy_configs"]["content_anchored"]
    assert (choice["context_cap"], choice["anchor_k"], choice["anchor_prefix"]) == (4096,8,False)
    hashes = meta["identity"]
    assert sha(source.read_bytes()) == hashes["source_file_sha256"]
    data = json.loads(source.read_bytes())
    assert data["source"] == meta["source"] and data["split"] == meta["split"] == "train"
    tok = Tokenizer.from_file(str(tokenizer))
    assert fingerprint(tok.to_str()) == hashes["tokenizer_sha256"]
    assert tok.truncation is None and tok.padding is None
    def tokens(t):
        return tuple(tok.encode(t, add_special_tokens=False).ids)
    def adapter(t, **kwargs):
        assert kwargs == dict(add_special_tokens=False, truncation=False)
        return {"input_ids": tokens(t)}
    # Leave enough room for insertion, and keep a retained neighbor on both sides of all three positions.
    pool = [d for d in meta["documents"] if len(d["chunk_ids"]) >= 5 and d["wrapped_tokens"] <= 8192-240]
    sample = sorted(pool, key=lambda d: sha(("phase4/0/"+d["doc_id"]).encode()))[:N]
    raw = {d["id"]:d["chunks"] for d in data["documents"]}
    docs = []
    for d in sample:
        did = d["doc_id"]
        chunks = sorted(raw[did], key=lambda c:int(c["id"].rsplit("_",1)[1]))
        assert [c["id"] for c in chunks] == d["chunk_ids"] == [f"{did}_{i}" for i in range(len(chunks))]
        old = tuple(AnchoredChunk(c["id"],c["text"],tokens(c["text"])) for c in chunks)
        assert [len(c.token_ids) for c in old] == [b-a for a,b in d["spans"]]
        assert sum(len(c.token_ids) for c in old)+2 == d["wrapped_tokens"]
        docs.append(dict(id=did, chunks=chunks, tokens_sha=fingerprint([c.token_ids for c in old]), trials={}))
    for j, doc in enumerate(docs):
        old = tuple(AnchoredChunk(c["id"],c["text"],tokens(c["text"])) for c in doc["chunks"])
        present = {c.token_ids for c in old}
        donor = docs[(j+1) % N]
        alternatives = [(c["id"], tokens(c["text"])) for c in donor["chunks"]]
        for pos, i in (("early",1),("middle",len(old)//2),("late",len(old)-2)):
            target = old[i]
            repl = _replacement(adapter, old, target)
            assert len(target.token_ids) == len(repl.token_ids) and repl.token_ids != target.token_ids
            key = next(k for k,seq in alternatives if 24 <= len(seq) <= 240
                       and abs(len(seq)-len(target.token_ids)) >= 20 and seq not in present)
            doc["trials"][pos] = dict(index=i, target=target.chunk_id, insert_id=f"{doc['id']}_new-{i}",
                                     donor=key, equal=repl.text, equal_sha=fingerprint(repl.token_ids))
    assert len(docs)==N
    export = dict(source=meta["source"],identity=hashes,index_sha=INDEX,document_pool=len(pool),
                  original_eligible=len(meta["documents"]),primary=4096,k=8,batch=16,seed=0,
                  settings=plan["encoder_settings"],documents=docs)
    save(out, encoded(export))
    print(len(pool),len(docs),sum(len(d["chunks"]) for d in docs),sha(out.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("index","source","frozen","tokenizer","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    prepare(**vars(parser.parse_args()))
