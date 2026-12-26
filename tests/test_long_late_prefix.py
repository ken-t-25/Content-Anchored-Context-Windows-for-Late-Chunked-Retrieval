"""Long Late + Prefix: every window reads the document lead, and exact refresh still matches a rebuild."""

from dataclasses import replace

import pytest
import torch

from latechunk.anchored import AnchoredChunk
from latechunk.encoding import plan_long_windows
from latechunk.positional_refresh import PositionalRefresh
from latechunk.study_data import StudyDocument
from latechunk.study_experiment import StudyConfig, resolve_policy_configs, POLICIES
from latechunk.study_refresh import encode_study_long_late, prefix_token_ids, study_prefix
from scripts.pilot_anchored import _as_document, _snapshots
from tests.test_refresh_integrity import harness  # noqa: F401  (fixture)


def _doc(encoder, words, title=""):
    chunks = tuple(AnchoredChunk(str(i), word, tuple(encoder.tokenizer(word, add_special_tokens=False)["input_ids"]))
                   for i, word in enumerate(words))
    return StudyDocument("doc", title, chunks, _as_document(encoder.tokenizer, "doc", chunks))


def test_prefixed_windows_fit_the_cap_and_own_each_content_position_once():
    ids = [101, *range(1, 21), 102]
    prefix = [90, 91, 92]
    plain = plan_long_windows(ids, 10, 2, "wrap", 101, 102)
    prefixed = plan_long_windows(ids, 10, 2, "wrap", 101, 102, prefix)
    assert len(prefixed) > len(plain)
    owned = []
    for start, end, owned_start, offset, window in prefixed:
        assert len(window) <= 10 and window[:4] == [101, *prefix] and window[-1] == 102
        assert offset == 1 + len(prefix) and window[offset:offset + end - start] == ids[start:end]
        owned.extend(range(owned_start, end))
    assert owned == list(range(1, 21))
    with pytest.raises(ValueError, match="wrap"):
        plan_long_windows(ids, 10, 2, "raw", prefix_ids=prefix)


def test_long_late_prefix_changes_vectors_and_keeps_the_plain_policy(harness):  # noqa: F811
    encoder, _ = harness
    doc = _doc(encoder, ["alpha two", "beta three", "delta", "theta tea", "gamma"])
    plain = encode_study_long_late(encoder, [doc], token_cap=9, overlap=2, batch_size=4)
    again = encode_study_long_late(encoder, [doc], token_cap=9, overlap=2, batch_size=4, prefix=False)
    prefixed = encode_study_long_late(encoder, [doc], token_cap=9, overlap=2, batch_size=4, prefix=True)
    torch.testing.assert_close(plain, again)
    assert plain.shape == prefixed.shape and not torch.allclose(plain, prefixed)


def test_positional_refresh_with_prefix_matches_rebuild_and_refreshes_on_title_change(harness):  # noqa: F811
    encoder, calls = harness
    doc = _doc(encoder, ["alpha two", "beta three", "delta", "theta tea", "gamma"])
    ids = tuple(chunk.chunk_id for chunk in doc.chunks)
    state = PositionalRefresh(encoder, window=9, overlap=2, special_tokens="wrap", oversized_singleton=True)
    for title in ("", "a new title"):
        current = replace(doc, title=title)
        lead = prefix_token_ids(encoder.tokenizer, study_prefix(current))
        stats = state.refresh(current.chunked, ids, lead)
        assert stats.rewritten_vectors == len(ids)
        expected = encode_study_long_late(encoder, [current], token_cap=9, overlap=2, batch_size=4, prefix=True)
        for key, vector in zip(ids, expected, strict=True):
            torch.testing.assert_close(state.vectors[key], vector, rtol=1e-5, atol=1e-6)
        calls.clear()
        assert state.refresh(current.chunked, ids, lead).refreshed_input_tokens == 0 and not calls


def test_edit_sequence_runs_long_late_prefix_alone_with_content_anchored(harness):  # noqa: F811
    from latechunk.development_checkpoint import MeasuredForwards
    from scripts.run_mldr_edits import sequence_record

    encoder, _ = harness
    doc = _doc(encoder, ["alpha two", "beta three", "delta", "theta tea", "gamma"])
    base = StudyConfig(context_cap=12, overlap=2, anchor_k=8, batch_size=16)
    resolved = resolve_policy_configs(base, {p: {} for p in POLICIES} | {"long_late": {"anchor_prefix": True}})
    configs = {"long_late": resolved["long_late"], "content_anchored": replace(base, anchor_prefix=True)}
    meter = MeasuredForwards(encoder, max_attention_cells=32)
    meter.install()
    try:
        for position in (0, 2, 4):
            record = sequence_record(encoder, doc, _snapshots(encoder.tokenizer, doc.chunks, position),
                                     configs, meter, {}, verify=True, trials=1)
            for op, methods in record["events"].items():
                assert methods.keys() == configs.keys()
                assert methods["long_late"]["max_rebuild_error"] is not None
                if op.startswith("noop"):
                    assert methods["long_late"]["encoder_calls"] == 0
            assert record["events"]["title_prefix"]["long_late"]["rewritten_vectors"] == len(doc.chunks)
    finally:
        meter.close()
