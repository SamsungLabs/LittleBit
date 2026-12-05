"""Regression tests for loading checkpoints (issue #33). Run with `python -m pytest tests`.

They run offline on CPU with a tiny random Llama saved the way main.py saves a trained model.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization.hub import LittleBitModel  # noqa: E402
from quantization.utils.quant_util import apply_littlebit_patch  # noqa: E402

QUANT_KEYS = ["quant_func", "eff_bit", "split_dim", "residual", "kv_factor", "min_split_dim", "quant_mod", "use_itq",
              "itq_n_iter"]


def _save_checkpoint(save_dir, tie_word_embeddings=False):
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                         tie_word_embeddings=tie_word_embeddings)
    args = argparse.Namespace(quant_func="STEBinary", quant_mod="LittleBitLinear", residual=False, split_dim=1024,
                              eff_bit=1.0, kv_factor=1.0, min_split_dim=8, use_itq=False, itq_n_iter=50,
                              model_id="tiny")
    model = apply_littlebit_patch(LlamaForCausalLM(config).float(), args, do_train=True)
    quant = {k: getattr(args, k) for k in QUANT_KEYS}
    with open(os.path.join(save_dir, "littlebit_config.json"), "w") as f:
        json.dump(quant, f)
    for k, v in quant.items():
        setattr(model.config, k, v)
    model.save_pretrained(save_dir, state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                          safe_serialization=True)


def _load(path, **kwargs):
    return LittleBitModel.from_pretrained(str(path), torch_dtype=torch.float32, device="cpu", **kwargs)


def _drop_keys(path, prefix):
    file = os.path.join(path, "model.safetensors")
    state_dict = load_file(file)
    dropped = sorted(k for k in state_dict if k.startswith(prefix))
    for k in dropped:
        del state_dict[k]
    save_file(state_dict, file, metadata={"format": "pt"})
    return dropped


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_complete_checkpoint_loads(tmp_path, tie_word_embeddings):
    _save_checkpoint(tmp_path, tie_word_embeddings)

    model = _load(tmp_path)

    with torch.no_grad():
        assert torch.isfinite(model(torch.randint(0, 128, (1, 8))).logits).all()


def test_missing_parameters_raise_and_list_every_key(tmp_path):
    _save_checkpoint(tmp_path)
    prefix = "model.layers.1.mlp.down_proj."
    expected = [k for k, _ in _load(tmp_path).model.named_parameters() if k.startswith(prefix)]
    _drop_keys(tmp_path, prefix)  # the file holds packed names (U_packed, ...), the model unpacked ones

    with pytest.raises(RuntimeError, match="missing from the checkpoint") as err:
        _load(tmp_path)

    assert expected
    for key in expected:
        assert f"'{key}'" in str(err.value)


def test_strict_false_keeps_the_old_zero_fill(tmp_path):
    _save_checkpoint(tmp_path)
    _drop_keys(tmp_path, "model.layers.1.mlp.down_proj.")

    model = _load(tmp_path, strict=False)

    assert (model.model.model.layers[1].mlp.down_proj.W_in == 0).all()


def test_quant_mod_override_reaches_the_loader(tmp_path):
    _save_checkpoint(tmp_path)

    with pytest.raises(Exception, match="DoesNotExist"):
        _load(tmp_path, quant_mod="DoesNotExist")


def test_quant_mod_is_read_from_littlebit_config(tmp_path):
    _save_checkpoint(tmp_path)
    file = tmp_path / "littlebit_config.json"
    file.write_text(json.dumps({**json.loads(file.read_text()), "quant_mod": "DoesNotExist"}))

    with pytest.raises(Exception, match="DoesNotExist"):
        _load(tmp_path)


def test_unknown_keyword_argument_raises(tmp_path):
    _save_checkpoint(tmp_path)

    with pytest.raises(TypeError, match="eff_bits"):
        _load(tmp_path, eff_bits=2.0)


def test_tied_checkpoint_missing_the_embedding_raises(tmp_path):
    # tie_weights() points lm_head at the embedding; if only lm_head.weight was saved, the embedding is zero.
    _save_checkpoint(tmp_path, tie_word_embeddings=True)
    file = os.path.join(tmp_path, "model.safetensors")
    state_dict = load_file(file)
    state_dict["lm_head.weight"] = state_dict.pop("model.embed_tokens.weight")
    save_file(state_dict, file, metadata={"format": "pt"})

    with pytest.raises(RuntimeError, match="model.embed_tokens.weight"):
        _load(tmp_path)
