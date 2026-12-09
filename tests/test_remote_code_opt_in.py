"""Regression tests for opting in to repository code (trust_remote_code). Run with `python -m pytest tests`.

The "remote code" here only writes a marker file when it is imported.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization.hub import LittleBitModel  # noqa: E402
from utils import datautils  # noqa: E402

CUSTOM_CONFIG = '''
import os
from pathlib import Path
from transformers import PretrainedConfig

Path(os.environ["LB_REMOTE_CODE_MARKER"]).write_text("imported")


class MarkerConfig(PretrainedConfig):
    model_type = "lb_remote_code_test"
'''


CUSTOM_MODEL = '''
import os
from pathlib import Path
from transformers import LlamaForCausalLM

Path(os.environ["LB_REMOTE_CODE_MARKER"]).write_text("imported")


class MarkerForCausalLM(LlamaForCausalLM):
    pass
'''


def _checkpoint_with_custom_code(path):
    path.mkdir()
    (path / "configuration_marker.py").write_text(CUSTOM_CONFIG)
    (path / "config.json").write_text(json.dumps({
        "model_type": "lb_remote_code_test",
        "auto_map": {"AutoConfig": "configuration_marker.MarkerConfig"},
    }))


def test_checkpoint_code_is_not_run_by_default(tmp_path, monkeypatch):
    marker = tmp_path / "marker"
    monkeypatch.setenv("LB_REMOTE_CODE_MARKER", str(marker))
    _checkpoint_with_custom_code(tmp_path / "ckpt")

    with pytest.raises(ValueError, match="trust_remote_code"):
        LittleBitModel.from_pretrained(str(tmp_path / "ckpt"), torch_dtype=torch.float32, device="cpu")

    assert not marker.exists()


def test_custom_model_code_under_builtin_config_is_not_run_by_default(tmp_path, monkeypatch):
    marker = tmp_path / "marker"
    monkeypatch.setenv("LB_REMOTE_CODE_MARKER", str(marker))
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "modeling_marker.py").write_text(CUSTOM_MODEL)
    (ckpt / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "auto_map": {"AutoModelForCausalLM": "modeling_marker.MarkerForCausalLM"},
    }))

    # AutoConfig succeeds (built-in llama), AutoModelForCausalLM.from_config runs with trust_remote_code=False,
    # and loading stops at the missing weights file without importing modeling_marker.py.
    with pytest.raises(FileNotFoundError, match="No model weights"):
        LittleBitModel.from_pretrained(str(ckpt), torch_dtype=torch.float32, device="cpu")

    assert not marker.exists()


def test_load_tokenizer_does_not_trust_remote_code_by_default(monkeypatch):
    calls = []

    class _Tokenizer:
        pad_token = "<pad>"

    def fake_from_pretrained(model_id, **kwargs):
        calls.append(kwargs)
        return _Tokenizer()

    monkeypatch.setattr(datautils.AutoTokenizer, "from_pretrained", fake_from_pretrained)

    datautils.load_tokenizer("some/model")
    datautils.load_tokenizer("some/model", trust_remote_code=True)

    assert [c["trust_remote_code"] for c in calls] == [False, True]


def test_load_tokenizer_slow_fallback_and_remote_code_refusal(monkeypatch):
    calls = []

    class _Tokenizer:
        pad_token = "<pad>"

    def fast_missing(model_id, **kwargs):
        calls.append(kwargs)
        if kwargs.get("use_fast"):
            raise OSError("no fast tokenizer")
        return _Tokenizer()

    monkeypatch.setattr(datautils.AutoTokenizer, "from_pretrained", fast_missing)
    datautils.load_tokenizer("some/model")
    assert [(c["use_fast"], c["trust_remote_code"]) for c in calls] == [(True, False), (False, False)]

    calls.clear()

    def remote_code_rejected(model_id, **kwargs):
        calls.append(kwargs)
        raise ValueError("Loading some/model requires trust_remote_code=True")

    monkeypatch.setattr(datautils.AutoTokenizer, "from_pretrained", remote_code_rejected)
    with pytest.raises(ValueError, match="trust_remote_code"):
        datautils.load_tokenizer("some/model")
    assert len(calls) == 1


def test_prepare_dataset_forwards_trust_remote_code_to_hash_tokenizer(tmp_path, monkeypatch):
    calls = []

    def fake_from_pretrained(model_id, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(datautils.AutoTokenizer, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(datautils, "load_from_disk", lambda path: "cached")
    fast_tok = SimpleNamespace(is_fast=True, name_or_path="some/model")

    datautils.prepare_dataset(argparse.Namespace(data_root=str(tmp_path), dataset="wikitext2"), fast_tok)
    datautils.prepare_dataset(
        argparse.Namespace(data_root=str(tmp_path), dataset="wikitext2", trust_remote_code=True), fast_tok
    )

    assert [(c["use_fast"], c["trust_remote_code"]) for c in calls] == [(False, False), (False, True)]
