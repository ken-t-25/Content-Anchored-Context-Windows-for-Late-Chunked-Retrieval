"""Atomic embedding checkpoints and resource-bounded Jina forward measurements."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from time import perf_counter

import torch


def tensor_digest(value: torch.Tensor) -> str:
    return hashlib.sha256(value.contiguous().numpy()).hexdigest()


def save_checkpoint(path: Path, vectors: torch.Tensor, identity: dict, statistics: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    vectors = vectors.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not torch.isfinite(vectors).all():
        raise ValueError("Nonfinite embedding in development checkpoint")
    with temporary.open("wb") as output:
        torch.save({"vectors": vectors, "identity": identity, "statistics": statistics,
                    "vector_sha256": tensor_digest(vectors)}, output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def load_checkpoint(path: Path, identity: dict, rows: int, width: int):
    value = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    vectors = value["vectors"]
    if value["identity"] != identity or vectors.shape != (rows, width) or vectors.dtype != torch.float32:
        raise ValueError(f"Checkpoint identity or shape mismatch: {path}")
    if tensor_digest(vectors) != value["vector_sha256"]:
        raise ValueError(f"Checkpoint vector checksum mismatch: {path}")
    return vectors, value["statistics"]


def bounded_batches(inputs, max_attention_cells: int):
    """Split an input batch deterministically using its padded attention footprint."""
    batch = []
    longest = 0
    for ids in inputs:
        if batch and (len(batch) + 1) * max(longest, len(ids)) ** 2 > max_attention_cells:
            yield batch
            batch, longest = [], 0
        batch.append(ids)
        longest = max(longest, len(ids))
    if batch:
        yield batch


class MeasuredForwards:
    def __init__(self, encoder, max_attention_cells: int):
        self.encoder = encoder
        self.original = encoder.token_embeddings
        self.max_attention_cells = max_attention_cells
        self._unmasked = False
        self._handle = None
        self.reset()

    def reset(self):
        self.statistics = {"encoder_calls": 0, "input_tokens": 0, "padded_input_tokens": 0,
                           "encoding_groups": 0, "encoder_seconds": 0.0, "max_padded_length": 0}

    def use_zero_mask_fast_path(self):
        # The pinned Jina model otherwise materializes a dense ALiBi + zero tensor for an unpadded sequence.
        def omit_zero_mask(_module, positional, keywords):
            if not self._unmasked:
                return None
            if "attention_mask" in keywords:
                mask = keywords["attention_mask"]
                if mask is not None and torch.count_nonzero(mask):
                    raise ValueError("Unexpected nonzero mask for an unpadded Jina input")
                return positional, keywords | {"attention_mask": None}
            if len(positional) > 1:
                mask = positional[1]
                if mask is not None and torch.count_nonzero(mask):
                    raise ValueError("Unexpected nonzero mask for an unpadded Jina input")
                return (positional[0], None, *positional[2:]), keywords
            return None

        self._handle = self.encoder.model.encoder.register_forward_pre_hook(omit_zero_mask, with_kwargs=True)

    def __call__(self, inputs):
        result = []
        for batch in bounded_batches(inputs, self.max_attention_cells):
            lengths = [len(ids) for ids in batch]
            longest = max(lengths)
            self._unmasked = self._handle is not None and all(length == longest for length in lengths)
            started = perf_counter()
            try:
                rows = self.original(batch)
            finally:
                self._unmasked = False
            self.statistics["encoder_seconds"] += perf_counter() - started
            self.statistics["encoder_calls"] += 1
            self.statistics["encoding_groups"] += len(batch)
            self.statistics["input_tokens"] += sum(lengths)
            self.statistics["padded_input_tokens"] += len(batch) * longest
            self.statistics["max_padded_length"] = max(self.statistics["max_padded_length"], longest)
            result.extend(rows)
        return result

    def install(self):
        self.encoder.token_embeddings = self

    def close(self):
        if self._handle is not None:
            self._handle.remove()
        del self.encoder.token_embeddings
