"""Exercise the eval CLI offline with local models and a recording lm-eval entry point."""
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel

from utils import datautils


def _run_cli(monkeypatch, model, tokenizer, *args):
    harness = Mock(return_value={"results": {}})
    evaluator = SimpleNamespace(simple_evaluate=harness)
    monkeypatch.setitem(sys.modules, "lm_eval", SimpleNamespace(evaluator=evaluator))
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(datautils, "load_tokenizer", lambda _, **kw: tokenizer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["eval.py", "--fp_eval", "true", "--zeroshot_task", "boolq", *args])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "eval.py"), run_name="__main__")
    return harness.call_args.kwargs["model_args"]["max_length"]


@pytest.mark.parametrize(("config", "args", "expected"), [
    ({"n_ctx": 512}, [], 512),
    ({"n_positions": 1024}, [], 1024),
    ({"max_position_embeddings": 32768}, [], 2048),
    ({"n_ctx": 2048, "max_position_embeddings": 512}, [], 512),
    ({"n_ctx": None, "n_positions": 1024}, [], 1024),
    ({}, [], 768),
    ({"max_position_embeddings": 8192}, ["--seqlen", "4096"], 4096),
])
def test_ppl_window_and_harness_context(monkeypatch, config, args, expected):
    windows = []

    class Model(torch.nn.Embedding):
        def forward(self, input_ids, use_cache=False):
            windows.append(input_ids.shape[1])
            return {"logits": super().forward(input_ids)}

    model = Model(3, 3)
    model.config = SimpleNamespace(**config)
    tokenizer = SimpleNamespace(model_max_length=768)
    corpus = SimpleNamespace(input_ids=torch.zeros(1, 4096, dtype=torch.long))
    monkeypatch.setattr(datautils, "get_wikitext2", lambda _: corpus)
    harness_length = _run_cli(monkeypatch, model, tokenizer, "--ppl_task", "wikitext2", *args)
    assert set(windows) == {expected}
    assert harness_length == (expected if args else None)


def test_harness_only_leaves_room_for_long_generation(monkeypatch):
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(max_position_embeddings=4096)
    assert _run_cli(monkeypatch, model, None, "--ppl_task", "") is None


@pytest.mark.parametrize(("args", "expected"), [([], 32), (["--seqlen", "16"], 16)])
def test_c4_new_ppl_uses_model_context_or_explicit_override(monkeypatch, args, expected):
    config = GPT2Config(n_positions=32, n_layer=1, n_head=1, n_embd=8, vocab_size=2)
    model = GPT2LMHeadModel(config)
    batches = []
    model.register_forward_pre_hook(lambda _, inputs: batches.append(tuple(inputs[0].shape)))

    docs = Dataset.from_dict({"text": ["document"]})
    monkeypatch.setattr(datautils, "load_dataset", lambda *a, **kw: docs)
    corpus = torch.zeros(1, 8192, dtype=torch.long)
    tokenizer = Mock(return_value=SimpleNamespace(input_ids=corpus))

    length = _run_cli(monkeypatch, model, tokenizer, "--ppl_task", "c4-new", "--batch_size", "64", *args)

    assert length == (expected if args else None)
    assert batches == [(64, expected)] * (corpus.numel() // (64 * expected))


@pytest.mark.parametrize("chunk", [512, 1024])
def test_c4_ppl_rechunks_the_original_sampled_tokens(monkeypatch, chunk):
    docs = [{"text": str(length)} for length in (512, 2100, 3000)]
    monkeypatch.setattr(datautils, "load_dataset", lambda *a, **kw: docs)

    def tokenizer(text, return_tensors):
        return SimpleNamespace(input_ids=(torch.arange(int(text)) % 3).unsqueeze(0))

    reference = datautils.get_eval_loaders("c4", tokenizer).input_ids
    batches = []

    class RecordingModel(torch.nn.Embedding):
        def forward(self, input_ids, use_cache=False):
            batches.append(input_ids)
            return {"logits": super().forward(input_ids)}

    _run_cli(monkeypatch, RecordingModel(3, 3), tokenizer,
             "--ppl_task", "c4", "--seqlen", str(chunk), "--batch_size", "64")

    assert reference.shape == (1, 256 * 2048)
    assert torch.equal(torch.cat(batches), reference.reshape(-1, chunk))
