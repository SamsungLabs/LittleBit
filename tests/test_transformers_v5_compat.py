"""Regression tests for transformers 4.x and 5.x compatibility. Run with `python -m pytest tests`."""
import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
import torch.nn as nn
from datasets import Dataset, DatasetDict
from transformers import (AutoModelForCausalLM, DynamicCache, LlamaConfig, LlamaForCausalLM,
                          Phi3Config, Phi3ForCausalLM, PretrainedConfig, PreTrainedModel)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from quantization.hub import LittleBitModel  # noqa: E402
from quantization.modules.attention import PhiQKVSplitAttention  # noqa: E402
from quantization.utils.quant_util import apply_littlebit_patch  # noqa: E402
from utils import datautils  # noqa: E402
from utils.utils import from_pretrained_compat_kwargs, prepare_model_for_training  # noqa: E402


def _train_args(**overrides):
    return argparse.Namespace(**{
        "model_id": "tiny/model", "per_device_train_batch_size": 2, "gradient_accumulation_steps": 1,
        "warmup_ratio": 0.03, "num_train_epochs": 1, "lr": 2e-5, "adam_beta1": 0.9, "adam_beta2": 0.999,
        "ds_config_path": None, "save_steps": 0, "save_total_limit": 2, "empty_cache_steps": 0, "report": [], "run_name": "compat-test",
        "trust_remote_code": False, **overrides,
    })


def test_get_training_arguments_warmup_compat_and_validation(tmp_path, monkeypatch, caplog):
    def v4(*, warmup_ratio: float = 0.0, warmup_steps: int = 0, **kwargs):
        assert not isinstance(warmup_steps, float)
        return SimpleNamespace(warmup_ratio=warmup_ratio, warmup_steps=warmup_steps)

    def v514(*, warmup_steps: float = 0, warmup_ratio: Optional[float] = None, **kwargs):
        assert warmup_ratio is None
        return SimpleNamespace(warmup_steps=warmup_steps)

    def v525(*, warmup_steps: float = 0, **kwargs):
        assert "warmup_ratio" not in kwargs
        return SimpleNamespace(warmup_steps=warmup_steps)

    monkeypatch.setattr(main, "TrainingArguments", v4)
    for ratio in (0.0, 0.05, 1.0):
        assert main.get_training_arguments(_train_args(warmup_ratio=ratio), str(tmp_path)).warmup_ratio == ratio

    for fn in (v514, v525):
        monkeypatch.setattr(main, "TrainingArguments", fn)
        for ratio in (0.0, 0.05):
            assert main.get_training_arguments(_train_args(warmup_ratio=ratio), str(tmp_path)).warmup_steps == ratio
        with pytest.raises(ValueError, match="warmup_ratio=1.0"):
            main.get_training_arguments(_train_args(warmup_ratio=1.0), str(tmp_path))

    for bad in (-0.1, 5.0, float("nan")):
        with pytest.raises(ValueError, match="warmup_ratio"):
            main.get_training_arguments(_train_args(warmup_ratio=bad), str(tmp_path))

    monkeypatch.undo()
    monkeypatch.setattr("transformers.training_args.is_torch_bf16_gpu_available", lambda: True)
    monkeypatch.setattr(logging.getLogger("transformers"), "propagate", True)
    with caplog.at_level(logging.WARNING, logger="transformers"):
        assert main.get_training_arguments(_train_args(warmup_ratio=0.0), str(tmp_path)).get_warmup_steps(100) == 0
        assert main.get_training_arguments(_train_args(warmup_ratio=0.05), str(tmp_path)).get_warmup_steps(100) == 5
    assert not any("warmup_ratio" in rec.getMessage() for rec in caplog.records)


def test_get_training_arguments_empty_cache_steps(tmp_path, monkeypatch):
    monkeypatch.setattr("transformers.training_args.is_torch_bf16_gpu_available", lambda: True)
    assert main.get_training_arguments(_train_args(empty_cache_steps=0), str(tmp_path)).torch_empty_cache_steps is None
    assert main.get_training_arguments(_train_args(empty_cache_steps=5), str(tmp_path)).torch_empty_cache_steps == 5
    with pytest.raises(ValueError, match="empty_cache_steps"):
        main.get_training_arguments(_train_args(empty_cache_steps=-1), str(tmp_path))


@pytest.mark.parametrize("has_dtype,torch_dtype_prop,has_kernels,expected", [
    (False, False, False, {"torch_dtype": torch.bfloat16}),
    (False, False, True, {"torch_dtype": torch.bfloat16, "use_kernels": False}),
    (False, True, False, {"dtype": torch.bfloat16}),
    (True, True, True, {"dtype": torch.bfloat16, "use_kernels": False}),
    (True, False, True, {"dtype": torch.bfloat16, "use_kernels": False}),
])
def test_from_pretrained_compat_kwargs_decoupled(monkeypatch, has_dtype, torch_dtype_prop, has_kernels, expected):
    for obj, name, present, value in (
        (PretrainedConfig, "dtype", has_dtype, None),
        (PretrainedConfig, "torch_dtype", torch_dtype_prop, property(lambda self: self.dtype)),
        (PreTrainedModel, "set_use_kernels", has_kernels, lambda self, *a, **k: None),
    ):
        monkeypatch.setattr(obj, name, value, raising=False) if present else monkeypatch.delattr(obj, name, raising=False)
    assert from_pretrained_compat_kwargs(torch.bfloat16) == expected


def test_real_from_pretrained_and_prepare_model_for_training(tmp_path, monkeypatch, caplog):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32)
    LlamaForCausalLM(cfg).save_pretrained(tmp_path)

    monkeypatch.setattr(logging.getLogger("transformers"), "propagate", True)
    with caplog.at_level(logging.WARNING, logger="transformers"):
        loaded = AutoModelForCausalLM.from_pretrained(str(tmp_path), **from_pretrained_compat_kwargs(torch.float32))
    assert next(loaded.parameters()).dtype == torch.float32
    assert getattr(loaded, "_use_kernels", False) is False
    assert not any("torch_dtype" in rec.getMessage() for rec in caplog.records)

    prepare_model_for_training(loaded)
    assert loaded.is_gradient_checkpointing is True
    assert not loaded.model.embed_tokens.weight.requires_grad and not loaded.lm_head.weight.requires_grad
    assert loaded.model.layers[0].self_attn.q_proj.weight.requires_grad

    calls = []
    monkeypatch.setattr(loaded, "activation_checkpointing_enable", lambda: calls.append("activation"), raising=False)
    prepare_model_for_training(loaded)
    assert calls == ["activation"]


@pytest.mark.parametrize("do_train", [True, False])
def test_phi3_qkv_split_attention_end_to_end(tmp_path, do_train):
    torch.manual_seed(0)
    config = Phi3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                        sliding_window=16, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if hasattr(config, "attention_bias"):
        delattr(config, "attention_bias")
    quant = dict(quant_func="STEBinary", quant_mod="LittleBitLinear", residual=False, split_dim=1024,
                 eff_bit=1.0, kv_factor=1.0, min_split_dim=8, use_itq=False, itq_n_iter=50)
    args = argparse.Namespace(**quant, model_id="tiny-phi3")
    tokens = torch.tensor([[1, 5, 9, 13]])

    if do_train:
        base = Phi3ForCausalLM(config).float().eval()
        attn0 = base.model.layers[0].self_attn
        attn0.qkv_proj = nn.Linear(attn0.qkv_proj.in_features, attn0.qkv_proj.out_features, bias=True)
        with torch.no_grad():
            expected = base(tokens, use_cache=False).logits
        attn0.__class__ = PhiQKVSplitAttention
        attn0.__quant_convert__(config=config)
        assert "qkv_proj" not in attn0._modules and attn0.q_proj.bias is not None
        with torch.no_grad():
            torch.testing.assert_close(base(tokens, use_cache=False).logits, expected, atol=1e-5, rtol=1e-5)

    trained = apply_littlebit_patch(Phi3ForCausalLM(config).float(), args, do_train=True)
    if do_train:
        model = trained.eval()
    else:
        (tmp_path / "littlebit_config.json").write_text(json.dumps(quant), encoding="utf-8")
        trained.save_pretrained(tmp_path, safe_serialization=True)
        model = LittleBitModel.from_pretrained(str(tmp_path), torch_dtype=torch.float32, device="cpu").model.eval()

    for layer in model.model.layers:
        assert isinstance(layer.self_attn, PhiQKVSplitAttention) and "qkv_proj" not in layer.self_attn._modules

    with torch.no_grad():
        full_out = model(tokens, use_cache=False)
        assert full_out.logits.shape == (1, 4, 64) and torch.isfinite(full_out.logits).all()

        cache = DynamicCache()
        model(tokens[:, :3], past_key_values=cache, use_cache=True)
        decode_out = model(tokens[:, 3:4], past_key_values=cache, use_cache=True)
        assert cache.get_seq_length() == 4
        torch.testing.assert_close(decode_out.logits, full_out.logits[:, 3:4], atol=1e-4, rtol=1e-4)

        model.config._attn_implementation = "eager"
        eager_out = model(tokens, use_cache=False, output_attentions=True)
        assert eager_out.attentions is not None and len(eager_out.attentions) == config.num_hidden_layers


def test_prepare_dataset_dataset_dir_validation_and_hash_cache(tmp_path, monkeypatch):
    saved_dir = tmp_path / "prepacked"
    ds = Dataset.from_dict({"input_ids": [[1, 2, 3]], "labels": [[1, 2, 3]]})
    ds.save_to_disk(str(saved_dir))

    monkeypatch.setattr(datautils.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: pytest.fail("AutoTokenizer should not run for dataset_dir"))
    fast_tok = SimpleNamespace(is_fast=True, name_or_path="unused/model")

    def ns(dataset_dir):
        return argparse.Namespace(dataset_dir=dataset_dir, data_root=str(tmp_path), dataset="wikitext2")

    assert datautils.prepare_dataset(ns(str(saved_dir)), fast_tok)["input_ids"] == [[1, 2, 3]]
    for empty in ("", "   "):
        with pytest.raises(ValueError, match="non-empty"):
            datautils.prepare_dataset(ns(empty), fast_tok)

    dict_dir = tmp_path / "as_dict"
    DatasetDict({"train": ds}).save_to_disk(str(dict_dir))
    with pytest.raises(ValueError, match="datasets.Dataset"):
        datautils.prepare_dataset(ns(str(dict_dir)), fast_tok)

    slow_tok = type("_SlowTok", (), {"is_fast": False, "__repr__": lambda self: "SlowTokenizer(vocab_size=32)"})()
    cached_dir = tmp_path / "wikitext2" / hashlib.sha256(repr(slow_tok).encode()).hexdigest()[:7]
    ds.save_to_disk(str(cached_dir))
    assert datautils.prepare_dataset(ns(None), slow_tok)["input_ids"] == [[1, 2, 3]]
