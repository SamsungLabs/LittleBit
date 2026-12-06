"""Regression tests for main.save_artifacts (issue #39). Run with `python -m pytest tests`.

They run offline on CPU with a tiny random Llama and the non-DeepSpeed save path. main.py imports deepspeed
(and wandb through the trainer setup); when they are not installed, stub modules stand in only while main.py
is imported.
"""
import argparse
import importlib
import importlib.machinery
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization.hub import LittleBitModel  # noqa: E402
from quantization.utils.quant_util import apply_littlebit_patch  # noqa: E402


def _import_main():
    stubbed = []
    for name in ("deepspeed", "wandb"):
        if importlib.util.find_spec(name) is None:
            stub = types.ModuleType(name)
            stub.__spec__ = importlib.machinery.ModuleSpec(name, None)
            sys.modules[name] = stub
            stubbed.append(name)
    try:
        return importlib.import_module("main")
    finally:
        for name in stubbed:
            sys.modules.pop(name, None)


main = _import_main()

QUANT_ARGS = dict(quant_func="STEBinary", quant_mod="LittleBitLinear", residual=False, split_dim=1024, eff_bit=1.0,
                  kv_factor=1.0, min_split_dim=8, use_itq=False, itq_n_iter=50)


def _trained_model():
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                         tie_word_embeddings=False)
    args = argparse.Namespace(model_id="tiny", **QUANT_ARGS)
    return apply_littlebit_patch(LlamaForCausalLM(config).float(), args, do_train=True)


def _args():
    return argparse.Namespace(ds_config_path=None, local_rank=-1, **QUANT_ARGS)


class _Tokenizer:
    def save_pretrained(self, save_dir):
        Path(save_dir, "tokenizer_config.json").write_text("{}")


class _Trainer:
    def __init__(self, world_process_zero):
        self._zero = world_process_zero

    def is_world_process_zero(self):
        return self._zero


def test_save_writes_a_loadable_checkpoint(tmp_path):
    model = _trained_model()

    main.save_artifacts(_Trainer(True), model, _Tokenizer(), str(tmp_path), _args())

    assert json.loads((tmp_path / "littlebit_config.json").read_text())["eff_bit"] == 1.0
    assert (tmp_path / "tokenizer_config.json").exists()
    LittleBitModel.from_pretrained(str(tmp_path), torch_dtype=torch.float32, device="cpu")


def test_save_failure_reaches_the_caller(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")

    with pytest.raises(OSError):
        main.save_artifacts(_Trainer(True), _trained_model(), _Tokenizer(), str(blocker / "out"), _args())


def test_only_the_global_main_process_writes(tmp_path):
    # args.local_rank stays -1, as under torchrun / accelerate launch.
    main.save_artifacts(_Trainer(False), _trained_model(), _Tokenizer(), str(tmp_path), _args())

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("rank, expected", [(None, True), ("0", True), ("1", False)])
def test_main_process_without_a_trainer_uses_rank(monkeypatch, rank, expected):
    if rank is None:
        monkeypatch.delenv("RANK", raising=False)
    else:
        monkeypatch.setenv("RANK", rank)

    assert main._is_main_process(object()) is expected
