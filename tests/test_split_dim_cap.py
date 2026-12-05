"""Regression tests for capping split_dim at min(in, out) (issue #35). Run with `python -m pytest tests`.

They run offline on CPU with a tiny random Llama whose k_proj/v_proj map 64 -> 32.
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization.functions import STEBinary  # noqa: E402
from quantization.hub import LittleBitModel  # noqa: E402
from quantization.modules import LittleBitLinear  # noqa: E402
from quantization.utils.quant_util import apply_littlebit_patch  # noqa: E402

QUANT_KEYS = ["quant_func", "eff_bit", "split_dim", "residual", "kv_factor", "min_split_dim", "quant_mod", "use_itq",
              "itq_n_iter"]


def _convert(in_features, out_features, eff_bit, residual=False):
    torch.manual_seed(0)
    layer = nn.Linear(in_features, out_features, bias=False)
    layer.__class__ = LittleBitLinear
    layer.__quant_convert__(do_train=True, quant_func=STEBinary, eff_bit=eff_bit, residual=residual, split_dim=1024,
                            min_split_dim=8)
    return layer


@pytest.mark.parametrize("residual", [False, True])
def test_split_dim_is_capped_and_matches_the_parameters(residual):
    with pytest.warns(UserWarning, match="capped at 32"):
        layer = _convert(256, 32, eff_bit=8.0, residual=residual)

    assert layer.split_dim == int(layer._split_dim_final) == 32
    assert tuple(layer.U.shape) == (32, 32) and tuple(layer.V.shape) == (32, 256)
    assert tuple(layer.u2.shape) == tuple(layer.v1.shape) == (1, 32)
    assert float(layer._eff_bit_actual) == pytest.approx(LittleBitLinear._compute_eff_bits(256, 32, 32, residual))


def test_split_dim_below_the_cap_is_unchanged():
    expected = LittleBitLinear._finalize_split_dim(LittleBitLinear._estimate_split_dim(256, 128, 1.0, False), 1024, 8)
    assert expected < 128
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layer = _convert(256, 128, eff_bit=1.0)

    assert layer.split_dim == expected


def _save_checkpoint(save_dir, residual):
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                         tie_word_embeddings=False)
    args = argparse.Namespace(quant_func="STEBinary", quant_mod="LittleBitLinear", residual=residual, split_dim=1024,
                              # High enough that k_proj/v_proj (64 -> 32) hit the cap; residual halves the rank.
                              eff_bit=8.0 if residual else 4.0, kv_factor=1.0, min_split_dim=8, use_itq=False,
                              itq_n_iter=50,
                              model_id="tiny")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = apply_littlebit_patch(LlamaForCausalLM(config).float(), args, do_train=True)
    quant = {k: getattr(args, k) for k in QUANT_KEYS}
    with open(os.path.join(save_dir, "littlebit_config.json"), "w") as f:
        json.dump(quant, f)
    for k, v in quant.items():
        setattr(model.config, k, v)
    model.save_pretrained(save_dir, state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                          safe_serialization=True)
    with torch.no_grad():
        return model(torch.arange(16).unsqueeze(0)).logits


def _load_logits(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LittleBitModel.from_pretrained(str(path), torch_dtype=torch.float32, device="cpu", fold=False)
    with torch.no_grad():
        return model(torch.arange(16).unsqueeze(0)).logits


@pytest.mark.parametrize("residual", [False, True])
def test_capped_checkpoint_round_trips(tmp_path, residual):
    trained = _save_checkpoint(tmp_path, residual)
    assert int(load_file(tmp_path / "model.safetensors")["model.layers.0.self_attn.k_proj._split_dim_final"]) == 32

    assert torch.equal(_load_logits(tmp_path), trained)


def test_checkpoint_saved_before_the_cap_still_loads(tmp_path):
    # Checkpoints trained before the fix hold the same tensors; only the bookkeeping buffers carry the uncapped value.
    trained = _save_checkpoint(tmp_path, residual=False)
    file = tmp_path / "model.safetensors"
    state_dict = load_file(file)
    key = "model.layers.0.self_attn.k_proj._split_dim_final"
    assert int(state_dict[key]) == 32
    state_dict[key] = torch.tensor(56)
    save_file(state_dict, file, metadata={"format": "pt"})

    assert torch.equal(_load_logits(tmp_path), trained)
