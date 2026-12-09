"""Regression tests for transformers 4.x and 5.x compatibility. Run with `python -m pytest tests`."""
import argparse
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import logging
import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    DynamicCache,
    LlamaConfig,
    LlamaForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    PreTrainedModel,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization.hub import LittleBitModel  # noqa: E402
from quantization.modules.attention import PhiQKVSplitAttention  # noqa: E402
from quantization.utils.quant_util import apply_littlebit_patch  # noqa: E402
from utils import datautils  # noqa: E402
from utils.transformers_compat import from_pretrained_kwargs  # noqa: E402
from utils.utils import prepare_model_for_training  # noqa: E402


def _import_main():
    stubbed = []
    if importlib.util.find_spec("deepspeed") is None:
        stub = types.ModuleType("deepspeed")
        stub.__spec__ = importlib.machinery.ModuleSpec("deepspeed", None)
        sys.modules["deepspeed"] = stub
        stubbed.append("deepspeed")
    try:
        return importlib.import_module("main")
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)


main = _import_main()


def _train_args(**overrides):
    defaults = dict(
        model_id="tiny/model",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        warmup_ratio=0.03,
        num_train_epochs=1,
        lr=2e-5,
        adam_beta1=0.9,
        adam_beta2=0.999,
        ds_config_path=None,
        report=[],
        run_name="compat-test",
        trust_remote_code=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_get_training_arguments_v4_v514_v525_and_installed(tmp_path, monkeypatch, caplog):
    class V4StrictArgs:
        def __init__(self, *, warmup_ratio: float = 0.0, warmup_steps: int = 0, **kwargs):
            if isinstance(warmup_steps, float):
                raise TypeError("v4 warmup_steps must be int")
            self.warmup_ratio = warmup_ratio
            self.warmup_steps = warmup_steps
            self.kwargs = kwargs

    class V514StrictArgs:
        def __init__(self, *, warmup_steps: float = 0, warmup_ratio: Optional[float] = None, **kwargs):
            if warmup_ratio is not None:
                raise AssertionError("warmup_ratio is deprecated on v5.14")
            self.warmup_steps = warmup_steps
            self.warmup_ratio = warmup_ratio
            self.kwargs = kwargs

    class V525StrictArgs:
        def __init__(self, *, warmup_steps: float = 0, **kwargs):
            if "warmup_ratio" in kwargs:
                raise TypeError("unexpected keyword argument 'warmup_ratio'")
            self.warmup_steps = warmup_steps
            self.kwargs = kwargs

    args = _train_args(warmup_ratio=0.05)

    monkeypatch.setattr(main, "TrainingArguments", V4StrictArgs)
    v4_out = main.get_training_arguments(args, str(tmp_path))
    assert v4_out.warmup_ratio == 0.05
    assert v4_out.warmup_steps == 0

    monkeypatch.setattr(main, "TrainingArguments", V514StrictArgs)
    v514_out = main.get_training_arguments(args, str(tmp_path))
    assert v514_out.warmup_steps == 0.05
    assert v514_out.warmup_ratio is None

    monkeypatch.setattr(main, "TrainingArguments", V525StrictArgs)
    v525_out = main.get_training_arguments(args, str(tmp_path))
    assert v525_out.warmup_steps == 0.05

    monkeypatch.undo()
    monkeypatch.setattr("transformers.training_args.is_torch_bf16_gpu_available", lambda: True)
    tf_logger = logging.getLogger("transformers")
    monkeypatch.setattr(tf_logger, "propagate", True)
    with caplog.at_level(logging.WARNING, logger="transformers"):
        real_args = main.get_training_arguments(args, str(tmp_path))
    assert real_args.get_warmup_steps(100) == 5
    assert not any("warmup_ratio" in rec.getMessage() for rec in caplog.records)


@pytest.mark.parametrize("has_hub_kernels", [True, False])
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_from_pretrained_callers_match_v5_and_v4_contract(tmp_path, monkeypatch, has_hub_kernels, trust_remote_code):
    if has_hub_kernels:
        if not hasattr(PreTrainedModel, "set_use_kernels"):
            monkeypatch.setattr(PreTrainedModel, "set_use_kernels", lambda self, *a, **k: None, raising=False)
    else:
        monkeypatch.delattr(PreTrainedModel, "set_use_kernels", raising=False)

    student_calls = []

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.weight = nn.Parameter(torch.zeros(2, 2))

    def fake_student_load(model_id, **kwargs):
        student_calls.append((model_id, dict(kwargs)))
        return _DummyModel()

    monkeypatch.setattr(main.AutoModelForCausalLM, "from_pretrained", fake_student_load)
    monkeypatch.setattr(main, "prepare_model_for_training", lambda m: m)
    monkeypatch.setattr(main, "apply_littlebit_patch", lambda m, args, do_train=True: m)
    monkeypatch.setattr(main, "print_trainable_parameters", lambda m: None)

    args = _train_args(trust_remote_code=trust_remote_code)
    main.load_student_model(args, device_map=None, torch_dtype=torch.bfloat16)

    teacher_calls = []

    def fake_teacher_load(model_id, **kwargs):
        teacher_calls.append((model_id, dict(kwargs)))
        return _DummyModel()

    ds_cfg = tmp_path / "zero3.json"
    ds_cfg.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(main.AutoModelForCausalLM, "from_pretrained", fake_teacher_load)
    monkeypatch.setattr(main, "HfDeepSpeedConfig", lambda cfg: None)
    monkeypatch.setattr(
        main.deepspeed,
        "initialize",
        lambda model, model_parameters, config: (model, None, None, None),
        raising=False,
    )
    main.load_teacher_model(args, num_gpus=1, torch_dtype=torch.bfloat16, config_path=str(ds_cfg))

    eval_calls = []

    def fake_eval_load(model_id, **kwargs):
        eval_calls.append((model_id, dict(kwargs)))
        return _DummyModel()

    harness = Mock(return_value={"results": {}})
    monkeypatch.setitem(sys.modules, "lm_eval", SimpleNamespace(evaluator=SimpleNamespace(simple_evaluate=harness)))
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", fake_eval_load)
    monkeypatch.setattr(datautils, "load_tokenizer", lambda *a, **k: SimpleNamespace(model_max_length=64))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval.py",
            "--model_id",
            "tiny/model",
            "--fp_eval",
            "True",
            "--trust_remote_code",
            str(trust_remote_code),
            "--ppl_task",
            "",
            "--zeroshot_task",
            "",
        ],
    )
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "eval.py"), run_name="__main__")

    for expected_dtype, calls in [
        (torch.bfloat16, student_calls),
        (torch.bfloat16, teacher_calls),
        (torch.float32, eval_calls),
    ]:
        assert len(calls) == 1
        model_id, kw = calls[0]
        assert model_id == "tiny/model"
        assert kw["trust_remote_code"] is trust_remote_code
        if has_hub_kernels:
            assert kw["dtype"] == expected_dtype
            assert kw["use_kernels"] is False
            assert "torch_dtype" not in kw
        else:
            assert kw["torch_dtype"] == expected_dtype
            assert "dtype" not in kw
            assert "use_kernels" not in kw

    assert student_calls[0][1]["low_cpu_mem_usage"] is True
    assert eval_calls[0][1]["low_cpu_mem_usage"] is True


def test_real_from_pretrained_and_checkpointing_on_installed_transformers(tmp_path, monkeypatch, caplog):
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    LlamaForCausalLM(cfg).save_pretrained(tmp_path)

    tf_logger = logging.getLogger("transformers")
    monkeypatch.setattr(tf_logger, "propagate", True)
    with caplog.at_level(logging.WARNING, logger="transformers"):
        loaded = AutoModelForCausalLM.from_pretrained(str(tmp_path), **from_pretrained_kwargs(torch.float32))
    assert next(loaded.parameters()).dtype == torch.float32
    assert getattr(loaded, "_use_kernels", False) is False
    assert not any("torch_dtype" in rec.getMessage() for rec in caplog.records)

    prepare_model_for_training(loaded)
    assert loaded.is_gradient_checkpointing is True
    assert not loaded.model.embed_tokens.weight.requires_grad
    assert not loaded.lm_head.weight.requires_grad
    assert loaded.model.layers[0].self_attn.q_proj.weight.requires_grad


def test_prepare_model_for_training_checkpointing_dispatch():
    class _BaseModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(8, 4)
            self.layer = nn.Linear(4, 4)
            self.lm_head = nn.Linear(4, 8)
            self.calls = []

        def enable_input_require_grads(self):
            self.calls.append("input_require_grads")

        def gradient_checkpointing_enable(self):
            self.calls.append("gradient_checkpointing_enable")

    class _V525Model(_BaseModel):
        def activation_checkpointing_enable(self):
            self.calls.append("activation_checkpointing_enable")

    legacy = _BaseModel()
    prepare_model_for_training(legacy)
    assert legacy.calls == ["input_require_grads", "gradient_checkpointing_enable"]
    assert not legacy.embed.weight.requires_grad
    assert not legacy.lm_head.weight.requires_grad
    assert legacy.layer.weight.requires_grad

    modern = _V525Model()
    prepare_model_for_training(modern)
    assert modern.calls == ["input_require_grads", "activation_checkpointing_enable"]
    assert not modern.embed.weight.requires_grad
    assert not modern.lm_head.weight.requires_grad
    assert modern.layer.weight.requires_grad


def _tiny_phi3_config():
    config = Phi3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        sliding_window=16,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    if hasattr(config, "attention_bias"):
        delattr(config, "attention_bias")
    return config


def _phi3_quant_args():
    return argparse.Namespace(
        quant_func="STEBinary",
        quant_mod="LittleBitLinear",
        residual=False,
        split_dim=1024,
        eff_bit=1.0,
        kv_factor=1.0,
        min_split_dim=8,
        use_itq=False,
        itq_n_iter=50,
        model_id="tiny-phi3",
    )


@pytest.mark.parametrize("do_train", [True, False])
def test_phi_qkv_split_attention_uncached_v5_and_v4_cache_paths(tmp_path, do_train):
    torch.manual_seed(0)
    config = _tiny_phi3_config()
    assert not hasattr(config, "attention_bias")
    args = _phi3_quant_args()

    trained = apply_littlebit_patch(Phi3ForCausalLM(config).float(), args, do_train=True)
    if do_train:
        model = trained.eval()
    else:
        quant = {
            k: getattr(args, k)
            for k in [
                "quant_func",
                "eff_bit",
                "split_dim",
                "residual",
                "kv_factor",
                "min_split_dim",
                "quant_mod",
                "use_itq",
                "itq_n_iter",
            ]
        }
        (tmp_path / "littlebit_config.json").write_text(json.dumps(quant), encoding="utf-8")
        for k, v in quant.items():
            setattr(trained.config, k, v)
        trained.save_pretrained(tmp_path, safe_serialization=True)
        model = LittleBitModel.from_pretrained(str(tmp_path), torch_dtype=torch.float32, device="cpu").model.eval()

    for layer in model.model.layers:
        assert isinstance(layer.self_attn, PhiQKVSplitAttention)
        assert not hasattr(layer.self_attn, "qkv_proj")
        assert hasattr(layer.self_attn, "q_proj")
        assert hasattr(layer.self_attn, "k_proj")
        assert hasattr(layer.self_attn, "v_proj")

    tokens = torch.tensor([[1, 5, 9, 13]])
    with torch.no_grad():
        full_out = model(tokens, use_cache=False)
        assert full_out.logits.shape == (1, 4, 64)
        assert torch.isfinite(full_out.logits).all()

        # Multi-step DynamicCache generation via v5 past_key_values keyword
        v5_cache = DynamicCache()
        prefill_out = model(tokens[:, :3], past_key_values=v5_cache, use_cache=True)
        assert v5_cache.get_seq_length() == 3
        assert torch.isfinite(prefill_out.logits).all()

        decode_out = model(tokens[:, 3:4], past_key_values=v5_cache, use_cache=True)
        assert v5_cache.get_seq_length() == 4
        assert torch.isfinite(decode_out.logits).all()
        torch.testing.assert_close(decode_out.logits, full_out.logits[:, 3:4], atol=1e-4, rtol=1e-4)

        # Direct v4 5-positional-arg call (past_key_value at slot 4, cache_position at slot 5)
        attn = model.model.layers[0].self_attn
        hidden = torch.randn(1, 3, config.hidden_size)
        pos_ids = torch.arange(3).unsqueeze(0)
        position_embeddings = model.model.rotary_emb(hidden, pos_ids)
        v4_cache = DynamicCache()
        attn_out, _ = attn(hidden, position_embeddings, None, v4_cache, torch.arange(3))
        assert attn_out.shape == (1, 3, config.hidden_size)
        assert torch.isfinite(attn_out).all()
        assert v4_cache.get_seq_length() == 3

        # output_attentions=True still captures attention weights under transformers 5.x
        model.config._attn_implementation = "eager"
        eager_out = model(tokens, use_cache=False, output_attentions=True)
        assert eager_out.attentions is not None and len(eager_out.attentions) == config.num_hidden_layers


def test_phi_qkv_split_attention_forwards_sliding_window_and_bias(monkeypatch):
    torch.manual_seed(0)
    config = _tiny_phi3_config()
    model = Phi3ForCausalLM(config).float()
    # Give layer 0 a biased qkv_proj to verify bias splitting derives from qkv_proj.bias without config.attention_bias.
    attn = model.model.layers[0].self_attn
    attn.qkv_proj = nn.Linear(attn.qkv_proj.in_features, attn.qkv_proj.out_features, bias=True)
    orig_bias = attn.qkv_proj.bias.detach().clone()
    q_dim = config.num_attention_heads * attn.head_dim
    kv_dim = config.num_key_value_heads * attn.head_dim

    attn.__class__ = PhiQKVSplitAttention
    attn.__quant_convert__(config=config)
    assert torch.equal(attn.q_proj.bias, orig_bias[:q_dim])
    assert torch.equal(attn.k_proj.bias, orig_bias[q_dim:q_dim + kv_dim])
    assert torch.equal(attn.v_proj.bias, orig_bias[q_dim + kv_dim:])

    seen_kwargs = []

    def recording_attention(module, query, key, value, attention_mask, **kwargs):
        seen_kwargs.append(dict(kwargs))
        out = torch.zeros(query.shape[0], query.shape[2], query.shape[1], query.shape[3], dtype=query.dtype)
        return out, None

    attn.config._attn_implementation = "eager"
    monkeypatch.setattr("quantization.modules.attention.eager_attention_forward", recording_attention)
    hidden = torch.randn(1, 3, config.hidden_size)
    pos_emb = model.model.rotary_emb(hidden, torch.arange(3).unsqueeze(0))

    attn(hidden, pos_emb, attention_mask=None)
    assert seen_kwargs[-1]["sliding_window"] == 16

    attn.config.sliding_window = None
    attn(hidden, pos_emb, attention_mask=None)
    assert "sliding_window" not in seen_kwargs[-1]


def test_prepare_dataset_dataset_dir_bypasses_tokenizer_and_preserves_hash_lookup(tmp_path, monkeypatch):
    saved_dir = tmp_path / "prepacked"
    ds = Dataset.from_dict({"input_ids": [[1, 2, 3], [4, 5, 6]], "labels": [[1, 2, 3], [4, 5, 6]]})
    ds.save_to_disk(str(saved_dir))

    def fail_tokenizer(*args, **kwargs):
        raise AssertionError("AutoTokenizer.from_pretrained should not run when dataset_dir is set")

    monkeypatch.setattr(datautils.AutoTokenizer, "from_pretrained", fail_tokenizer)
    fast_tok = SimpleNamespace(is_fast=True, name_or_path="unused/model")
    direct = datautils.prepare_dataset(
        argparse.Namespace(dataset_dir=str(saved_dir), data_root=str(tmp_path), dataset="wikitext2"),
        fast_tok,
    )
    assert direct["input_ids"] == [[1, 2, 3], [4, 5, 6]]

    # Without dataset_dir, prepare_dataset resolves the tokenizer-hash cache directory under data_root/dataset.
    class _SlowTokenizer:
        is_fast = False

        def __repr__(self):
            return "SlowTokenizer(vocab_size=32, model_max_length=64)"

    slow_tok = _SlowTokenizer()
    expected_hash = hashlib.sha256(repr(slow_tok).encode()).hexdigest()[:7]
    cached_dir = tmp_path / "wikitext2" / expected_hash
    ds.save_to_disk(str(cached_dir))

    cached = datautils.prepare_dataset(
        argparse.Namespace(dataset_dir=None, data_root=str(tmp_path), dataset="wikitext2"),
        slow_tok,
    )
    assert cached["input_ids"] == [[1, 2, 3], [4, 5, 6]]


def test_main_cli_accepts_dataset_dir(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert main.get_args().dataset_dir is None

    monkeypatch.setattr(sys, "argv", ["main.py", "--dataset_dir", "/tmp/prepacked"])
    assert main.get_args().dataset_dir == "/tmp/prepacked"
