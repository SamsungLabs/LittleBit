"""Regression tests for the evaluation data path (issue #31). Run with `python -m pytest tests`.

They run offline: the tokenizer is built in memory and C4 is replaced by a fake split.
"""
import random
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import datautils  # noqa: E402


def _tokenizer_with_non_llama2_ids():
    """A tokenizer whose BOS/EOS are not 1/2, like Qwen, Llama 3 or Gemma."""
    vocab = {"<unk>": 0, "a": 1, "b": 2, "<|bos|>": 3, "<|eos|>": 4}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<|bos|>",
                                   eos_token="<|eos|>")


def test_get_eval_loaders_leaves_tokenizer_untouched(monkeypatch):
    tokenizer = _tokenizer_with_non_llama2_ids()
    monkeypatch.setattr(datautils, "get_wikitext2", lambda tok: "loader")

    assert datautils.get_eval_loaders("wikitext2", tokenizer) == "loader"
    assert (tokenizer.bos_token_id, tokenizer.eos_token_id) == (3, 4)
    assert (tokenizer.bos_token, tokenizer.eos_token) == ("<|bos|>", "<|eos|>")


class _LengthTokenizer:
    """Encodes a document to `int(text)` tokens whose ids are their positions."""

    def __call__(self, text, return_tensors=None):
        class Encoding:
            input_ids = torch.arange(int(text)).unsqueeze(0)

        return Encoding()


def _patch_c4(monkeypatch, lengths):
    docs = [{"text": str(n)} for n in lengths]
    monkeypatch.setattr(datautils, "load_dataset", lambda *a, **k: docs)
    return docs


def _old_get_c4_windows(docs, tokenizer, seqlen):
    """The sampler before the fix, for documents that never hit the crash."""
    random.seed(0)
    out = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(docs) - 1)
            tmp = tokenizer(docs[i]["text"], return_tensors="pt")
            if tmp.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
        out.append(tmp.input_ids[:, i:i + seqlen])
    return torch.hstack(out)


def test_get_c4_accepts_exact_windows_without_drawing_an_offset(monkeypatch):
    seqlen = 8
    docs = _patch_c4(monkeypatch, [seqlen] * 9)
    document_draws = iter([0] * 256)

    def draw_document(low, high):
        assert (low, high) == (0, len(docs) - 1)
        return next(document_draws)

    monkeypatch.setattr(random, "randint", draw_document)
    valenc = datautils.get_eval_loaders("c4", _LengthTokenizer(), seqlen=seqlen)

    assert torch.equal(valenc.input_ids, torch.arange(seqlen).repeat(1, 256))


def test_get_c4_windows_unchanged_when_no_document_is_exactly_seqlen(monkeypatch):
    seqlen = 8
    tokenizer = _LengthTokenizer()
    docs = _patch_c4(monkeypatch, [3, 20, 9, 50, 12, 7, 33])

    valenc = datautils.get_c4(tokenizer, seqlen=seqlen)

    assert torch.equal(valenc.input_ids, _old_get_c4_windows(docs, tokenizer, seqlen))

