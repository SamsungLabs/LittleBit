"""Tests for main.load_teacher_model's --teacher_offload paths. Run with `python -m pytest tests`.

They run offline on CPU with a tiny random Llama; DeepSpeed is not needed.
"""
import argparse
import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402


def _args(tmp_path, teacher_offload):
    LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=2)).save_pretrained(tmp_path)
    return argparse.Namespace(model_id=str(tmp_path), teacher_offload=teacher_offload, trust_remote_code=True)


def test_accelerate_offload_loads_a_frozen_teacher_with_the_training_flags(tmp_path, monkeypatch):
    seen = []
    from_pretrained = main.AutoModelForCausalLM.from_pretrained
    monkeypatch.setattr(main.AutoModelForCausalLM, "from_pretrained",
                        lambda *args, **kwargs: seen.append(kwargs) or from_pretrained(*args, **kwargs))

    teacher = main.load_teacher_model(_args(tmp_path, "accelerate"), None, torch.bfloat16)

    assert seen[0]["trust_remote_code"] is True
    assert not teacher.training and teacher.config.use_cache is False
    assert all(p.dtype == torch.bfloat16 and not p.requires_grad for p in teacher.parameters())


def test_accelerate_offload_refuses_multiple_processes(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="single process"):
        main.load_teacher_model(_args(tmp_path, "accelerate"), 1, torch.bfloat16)


def test_auto_offload_picks_accelerate_only_on_windows(monkeypatch):
    args = argparse.Namespace(teacher_offload="auto")
    monkeypatch.setattr(main.sys, "platform", "win32")
    assert main.resolve_teacher_offload(args) == "accelerate"
    monkeypatch.setattr(main.sys, "platform", "linux")
    assert main.resolve_teacher_offload(args) == "deepspeed"


def test_deepspeed_offload_without_deepspeed_raises_import_error(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "deepspeed", None)
    with pytest.raises(ImportError, match="--teacher_offload accelerate"):
        main.load_teacher_model(_args(tmp_path, "deepspeed"), 1, torch.bfloat16)
