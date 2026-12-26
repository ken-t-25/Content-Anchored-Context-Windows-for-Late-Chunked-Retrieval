"""Input-format hooks for non-Jina contextual encoders (InSeNT): templates, separators and prompts."""

from types import SimpleNamespace

import torch

from latechunk.encoding import CHUNK_SEPARATOR_ATTR, Encoder, _install_single_template
from latechunk.group_encoding import group_input

CLS, SEP, PAD = 1, 2, 0


class TemplateOnlyTokenizer:
    """Mimics PreTrainedTokenizerFast: the post-processor wraps, build_inputs_with_special_tokens does not."""

    cls_token_id, sep_token_id, pad_token_id = CLS, SEP, PAD

    def __call__(self, text, add_special_tokens=True, truncation=False, verbose=False):
        if isinstance(text, list):
            return {"input_ids": [self(t, add_special_tokens)["input_ids"] for t in text]}
        ids = [100 + ord(c) for c in text]
        return {"input_ids": [CLS, *ids, SEP] if add_special_tokens else ids}

    def build_inputs_with_special_tokens(self, ids, ids_1=None):
        return list(ids)


class BertLikeTokenizer(TemplateOnlyTokenizer):
    def build_inputs_with_special_tokens(self, ids, ids_1=None):
        return [CLS, *ids, SEP]


def test_template_is_installed_only_when_missing():
    plain = TemplateOnlyTokenizer()
    _install_single_template(plain)
    assert plain.build_inputs_with_special_tokens([7, 8]) == [CLS, 7, 8, SEP]
    bert = BertLikeTokenizer()
    original = bert.build_inputs_with_special_tokens
    _install_single_template(bert)
    assert bert.build_inputs_with_special_tokens == original


def test_separators_sit_between_chunks_and_outside_spans():
    tok = BertLikeTokenizer()
    assert group_input(tok, [[5, 6], [7]]).token_ids == (CLS, 5, 6, 7, SEP)
    setattr(tok, CHUNK_SEPARATOR_ATTR, (SEP,))
    unit = group_input(tok, [[5, 6], [7], [8, 9]], prefix=[4])
    assert unit.token_ids == (CLS, 4, 5, 6, SEP, 7, SEP, 8, 9, SEP)
    assert [unit.token_ids[a:b] for a, b in unit.spans] == [(5, 6), (7,), (8, 9)]
    assert group_input(tok, [[5]]).token_ids == (CLS, 5, SEP)


def _prompted_encoder():
    encoder = Encoder.__new__(Encoder)
    encoder.tokenizer = BertLikeTokenizer()
    encoder.device = "cpu"
    encoder.max_length = 32
    encoder.query_prompt = "q:"
    encoder._document_prefix_ids = (90, 91)
    encoder._query_mode = False
    seen = []

    def model(input_ids, attention_mask):
        seen.append(input_ids.tolist())
        return (input_ids.unsqueeze(-1).float().repeat(1, 1, 3),)

    model.config = SimpleNamespace(hidden_size=3)
    encoder.model = model
    return encoder, seen


def test_document_prompt_is_encoded_then_dropped():
    encoder, seen = _prompted_encoder()
    rows = encoder.token_embeddings([[CLS, 5, 6, SEP], [CLS, 7, SEP]])
    assert seen[-1] == [[CLS, 90, 91, 5, 6, SEP], [CLS, 90, 91, 7, SEP, PAD]]
    assert [r[:, 0].tolist() for r in rows] == [[CLS, 5, 6, SEP], [CLS, 7, SEP]]


def test_queries_get_query_prompt_and_no_document_prompt():
    encoder, seen = _prompted_encoder()
    encoder.encode_queries(["ab"], batch_size=1)
    assert seen[-1] == [[CLS, 100 + ord("q"), 100 + ord(":"), 100 + ord("a"), 100 + ord("b"), SEP]]
    assert encoder._query_mode is False
    assert encoder.input_format()["query_prompt"] == "q:"


def test_default_encoder_reports_no_input_format():
    encoder = SimpleNamespace()
    assert Encoder.input_format(encoder) is None


def test_edited_documents_follow_the_group_input_format():
    from latechunk.anchored import AnchoredChunk
    from scripts.pilot_anchored import _as_document

    chunks = (AnchoredChunk("a", "x", (5, 6)), AnchoredChunk("b", "y", (7,)), AnchoredChunk("c", "z", (8, 9)))
    tok = BertLikeTokenizer()
    plain = _as_document(tok, "d", chunks)
    assert plain.input_ids == [CLS, 5, 6, 7, 8, 9, SEP]  # Jina format: the plain wrapped concatenation.
    assert plain.spans == [(1, 3), (3, 4), (4, 6)]
    setattr(tok, CHUNK_SEPARATOR_ATTR, (SEP,))
    separated = _as_document(tok, "d", chunks)
    unit = group_input(tok, [c.token_ids for c in chunks])
    assert separated.input_ids == list(unit.token_ids) == [CLS, 5, 6, SEP, 7, SEP, 8, 9, SEP]
    assert separated.spans == list(unit.spans) and separated.texts == ["x", "y", "z"]
