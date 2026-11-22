from types import SimpleNamespace

import pytest
import torch

from latechunk.development_checkpoint import MeasuredForwards, bounded_batches, load_checkpoint, save_checkpoint
from scripts.run_mldr_development import local_alias, plan_shards


def test_checkpoint_repeats_exact_vectors_without_reencoding(tmp_path):
    path = tmp_path / "shard.pt"
    identity = {"run": "plan", "doc_start": 0}
    vectors = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    statistics = {"encoder_calls": 1}
    save_checkpoint(path, vectors, identity, statistics)
    torch.testing.assert_close(load_checkpoint(path, identity, 2, 2)[0], vectors)
    assert load_checkpoint(path, identity, 2, 2)[1] == statistics
    with pytest.raises(ValueError, match="identity or shape"):
        load_checkpoint(path, identity | {"run": "other"}, 2, 2)
    with pytest.raises(ValueError, match="identity or shape"):
        load_checkpoint(path, identity, 1, 2)
    with pytest.raises(FileExistsError):
        save_checkpoint(path, vectors, identity, statistics)


def test_attention_footprint_splits_large_batches_without_losing_ids():
    inputs = [tuple(range(n)) for n in (2, 2, 9, 2, 2)]
    assert list(bounded_batches(inputs, 64)) == [inputs[:2], inputs[2:3], inputs[3:]]
    called = []

    def encode(batch):
        called.append(list(batch))
        return [torch.tensor(ids) for ids in batch]

    meter = MeasuredForwards(SimpleNamespace(token_embeddings=encode), 64)
    actual = meter(inputs)
    assert [tuple(x.tolist()) for x in actual] == inputs
    assert len(called) == meter.statistics["encoder_calls"] == 3
    assert meter.statistics["input_tokens"] == meter.statistics["padded_input_tokens"] == 17
    assert meter.statistics["encoding_groups"] == 5


def test_doc_shards_and_exact_alias_have_no_holes():
    rows = plan_shards([{"chunk_ids": [str(i)] * (i + 1)} for i in range(5)], 2)
    assert rows == [
        {"doc_start": 0, "doc_end": 2, "row_start": 0, "row_end": 3},
        {"doc_start": 2, "doc_end": 4, "row_start": 3, "row_end": 10},
        {"doc_start": 4, "doc_end": 5, "row_start": 10, "row_end": 15},
    ]
    source = {"policy": "local_contextual", "config": {"context_cap": 2048}}
    current = {"policy": "local_contextual", "config": {"context_cap": 4096}}
    assert local_alias(current, {"local-2048": source}, {"max_wrapped_radius_one_neighborhood": 1900}) is source
    assert local_alias(current, {"local-2048": source}, {"max_wrapped_radius_one_neighborhood": 2049}) is None
