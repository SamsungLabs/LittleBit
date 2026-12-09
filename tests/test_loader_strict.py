"""Regression tests for loading checkpoints (issue #33). Run with `python -m pytest tests`.

They run offline on CPU with a tiny random Llama saved the way main.py saves a trained model.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, LlamaForCausalLM, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization.hub import LittleBitConfig, LittleBitModel  # noqa: E402
from quantization.utils.quant_util import apply_littlebit_patch  # noqa: E402

QUANT_KEYS = ["quant_func", "eff_bit", "split_dim", "residual", "kv_factor", "min_split_dim", "quant_mod", "use_itq",
              "itq_n_iter"]
_HAS_TORCHSCRIPT_CLONE = hasattr(LlamaForCausalLM, "_tie_or_clone_weights")


def _save_checkpoint(save_dir, tie_word_embeddings=False, model_cls=LlamaForCausalLM, min_split_dim=8):
    torch.manual_seed(0)
    config = model_cls.config_class(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                    max_position_embeddings=64, tie_word_embeddings=tie_word_embeddings)
    args = argparse.Namespace(quant_func="STEBinary", quant_mod="LittleBitLinear", residual=False, split_dim=1024,
                              eff_bit=1.0, kv_factor=1.0, min_split_dim=min_split_dim, use_itq=False, itq_n_iter=50,
                              model_id="tiny")
    model = apply_littlebit_patch(model_cls(config).float(), args, do_train=True)
    quant = {k: getattr(args, k) for k in QUANT_KEYS}
    with open(os.path.join(save_dir, "littlebit_config.json"), "w") as f:
        json.dump(quant, f)
    for k, v in quant.items():
        setattr(model.config, k, v)
    model.save_pretrained(save_dir, state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                          safe_serialization=True)


def _load(path, **kwargs):
    return LittleBitModel.from_pretrained(str(path), torch_dtype=torch.float32, device="cpu", **kwargs)


def _update_config(path, **fields):
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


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


def test_load_in_a_fresh_python_process(tmp_path):
    _save_checkpoint(tmp_path)
    subprocess.run(
        [sys.executable, "-c", "import sys, torch\nfrom quantization.hub import LittleBitModel\n"
         "model = LittleBitModel.from_pretrained(sys.argv[1], torch_dtype=torch.float32, device='cpu')\n"
         "assert torch.isfinite(model(torch.tensor([[1, 2]])).logits).all()", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], check=True,
    )


@pytest.mark.parametrize("torchscript", [False, True])
def test_missing_parameters_raise_and_list_every_key(tmp_path, torchscript):
    _save_checkpoint(tmp_path, tie_word_embeddings=torchscript)
    prefix = "model.layers.1.mlp.down_proj."
    expected = [k for k, _ in _load(tmp_path).model.named_parameters() if k.startswith(prefix)]
    _update_config(tmp_path / "config.json", torchscript=torchscript)
    _drop_keys(tmp_path, prefix)  # the file holds packed names (U_packed, ...), the model unpacked ones

    with pytest.raises(RuntimeError, match="missing from the checkpoint") as err:
        _load(tmp_path)

    assert expected
    assert "'lm_head.weight'" not in str(err.value)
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


def test_legacy_positional_config():
    config = LittleBitConfig("STEBinary", 1.0, 1024, False, 1.0, 8, True, 30)
    assert config.use_itq is True
    assert config.itq_n_iter == 30
    assert config.quant_mod == "LittleBitLinear"


def test_quant_mod_default_in_littlebit_config_wins_over_stale_model_config(tmp_path):
    _save_checkpoint(tmp_path)
    _update_config(tmp_path / "config.json", quant_mod="StaleModule")
    assert _load(tmp_path).littlebit_config.quant_mod == "LittleBitLinear"

    path = tmp_path / "littlebit_config.json"
    quant_config = json.loads(path.read_text())
    del quant_config["quant_mod"]
    path.write_text(json.dumps(quant_config))
    with pytest.raises(ValueError, match="StaleModule"):
        _load(tmp_path)
    assert _load(tmp_path, quant_mod="LittleBitLinear").littlebit_config.quant_mod == "LittleBitLinear"


def test_model_config_only_preserves_legacy_fields(tmp_path):
    _save_checkpoint(tmp_path, min_split_dim=4)
    (tmp_path / "littlebit_config.json").unlink()
    _update_config(tmp_path / "config.json", itq_n_iter=30, num_expert=6)
    config = _load(tmp_path).littlebit_config
    assert config.min_split_dim == 4
    assert config.itq_n_iter == 30
    assert config.num_expert == 6


@pytest.mark.parametrize("overrides", [{}, {"eff_bit": 1.0}])
def test_returned_model_config_reflects_effective_quantization(tmp_path, overrides):
    _save_checkpoint(tmp_path)
    _update_config(tmp_path / "config.json", eff_bit=3.0, quant_mod="StaleModule", is_po2=True, num_expert=6)
    if overrides:
        _update_config(tmp_path / "littlebit_config.json", eff_bit=2.0)

    model = _load(tmp_path, **overrides)

    assert model.config.eff_bit == model.littlebit_config.eff_bit == 1.0
    assert model.config.quant_mod == model.littlebit_config.quant_mod == "LittleBitLinear"
    assert model.config.is_po2 is True
    assert model.config.num_expert == 6


def test_unknown_keyword_argument_raises(tmp_path):
    _save_checkpoint(tmp_path)

    with pytest.raises(TypeError, match="eff_bits"):
        _load(tmp_path, eff_bits=2.0)


@pytest.mark.parametrize("torchscript", [False, True])
def test_tied_checkpoint_missing_the_embedding_raises(tmp_path, torchscript):
    # tie_weights() points lm_head at the embedding; if only lm_head.weight was saved, the embedding is zero.
    _save_checkpoint(tmp_path, tie_word_embeddings=True)
    _update_config(tmp_path / "config.json", torchscript=torchscript)
    file = os.path.join(tmp_path, "model.safetensors")
    state_dict = load_file(file)
    state_dict["lm_head.weight"] = state_dict.pop("model.embed_tokens.weight")
    save_file(state_dict, file, metadata={"format": "pt"})

    with pytest.raises(RuntimeError, match="model.embed_tokens.weight"):
        _load(tmp_path)


@pytest.mark.parametrize("model_cls", [LlamaForCausalLM, Qwen3ForCausalLM])
def test_torchscript_loads_embedding_only_checkpoint(tmp_path, model_cls):
    _save_checkpoint(tmp_path, tie_word_embeddings=True, model_cls=model_cls)
    state = load_file(tmp_path / "model.safetensors")
    assert "lm_head.weight" not in state
    tokens = torch.tensor([[2, 3, 5, 8]])
    reference = _load(tmp_path)
    assert reference.model.get_output_embeddings().weight is reference.model.get_input_embeddings().weight

    _update_config(tmp_path / "config.json", torchscript=True, use_cache=False)
    loaded = _load(tmp_path)
    source = loaded.model.get_input_embeddings().weight
    clone = loaded.model.get_output_embeddings().weight
    if _HAS_TORCHSCRIPT_CLONE:
        assert source.data_ptr() != clone.data_ptr()
    else:
        assert clone is source
    assert torch.equal(clone, state["model.embed_tokens.weight"])
    with torch.no_grad():
        torch.testing.assert_close(loaded(tokens)[0], reference(tokens)[0])


@pytest.mark.parametrize("clone_detached_embedding", [False, True])
def test_registered_delegating_model_loads_torchscript_clone(tmp_path, clone_detached_embedding):
    class DelegatingLlama(LlamaForCausalLM):
        def tie_weights(self, *args, **kwargs):
            res = super().tie_weights(*args, **kwargs)
            if not _HAS_TORCHSCRIPT_CLONE:
                self._tie_weights()
            return res

        def _tie_weights(self):
            self.lm_head.out_features = self.config.vocab_size
            if clone_detached_embedding:
                self.lm_head.weight = torch.nn.Parameter(self.get_input_embeddings().weight.detach().clone())

    _save_checkpoint(tmp_path, tie_word_embeddings=True)
    _update_config(tmp_path / "config.json", torchscript=True)
    state = load_file(tmp_path / "model.safetensors")
    assert "lm_head.weight" not in state
    with patch.dict(AutoModelForCausalLM._model_mapping._extra_content):
        AutoModelForCausalLM.register(DelegatingLlama.config_class, DelegatingLlama, exist_ok=True)
        # transformers 5.x ignores register() for built-in transformers.* config classes.
        AutoModelForCausalLM._model_mapping._extra_content[DelegatingLlama.config_class] = DelegatingLlama
        model = _load(tmp_path).model

    assert isinstance(model, DelegatingLlama)
    head = model.get_output_embeddings().weight
    if _HAS_TORCHSCRIPT_CLONE or clone_detached_embedding:
        assert head.data_ptr() != model.get_input_embeddings().weight.data_ptr()
    else:
        assert head is model.get_input_embeddings().weight
    assert torch.equal(head, state["model.embed_tokens.weight"])


@pytest.mark.parametrize("fake_head", [None, 0., 1.])
def test_zero_embedding_requires_a_real_torchscript_clone(tmp_path, monkeypatch, fake_head):
    _save_checkpoint(tmp_path, tie_word_embeddings=True)
    _update_config(tmp_path / "config.json", torchscript=True)
    path = tmp_path / "model.safetensors"
    state = load_file(path)
    state["model.embed_tokens.weight"].zero_()
    save_file(state, path, metadata={"format": "pt"})

    if fake_head is None:
        assert _load(tmp_path).model.get_output_embeddings().weight.count_nonzero() == 0
    elif _HAS_TORCHSCRIPT_CLONE:
        def unrelated_head(self, output, source):
            output.weight = torch.nn.Parameter(torch.full_like(source.weight, fake_head))

        monkeypatch.setattr(LlamaForCausalLM, "_tie_or_clone_weights", unrelated_head)
        with pytest.raises(RuntimeError, match="lm_head.weight"):
            _load(tmp_path)
    else:
        def unrelated_head(self, *args, **kwargs):
            source = self.get_input_embeddings().weight
            self.get_output_embeddings().weight = torch.nn.Parameter(torch.full_like(source, fake_head))

        monkeypatch.setattr(LlamaForCausalLM, "tie_weights", unrelated_head)
        with pytest.raises(RuntimeError, match="lm_head.weight"):
            _load(tmp_path)


def test_modified_torchscript_clone_is_not_a_tied_weight(tmp_path, monkeypatch):
    _save_checkpoint(tmp_path, tie_word_embeddings=True)
    _update_config(tmp_path / "config.json", torchscript=True)
    tie_weights = LlamaForCausalLM.tie_weights

    def zero_head(self, *args, **kwargs):
        tie_weights(self, *args, **kwargs)
        if not _HAS_TORCHSCRIPT_CLONE:
            self.get_output_embeddings().weight = torch.nn.Parameter(self.get_input_embeddings().weight.clone())
        if not self.get_output_embeddings().weight.is_meta:
            with torch.no_grad():
                self.get_output_embeddings().weight.zero_()

    monkeypatch.setattr(LlamaForCausalLM, "tie_weights", zero_head)
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        _load(tmp_path)


def test_later_tie_hook_cannot_replace_the_clone_with_an_equal_head(tmp_path, monkeypatch):
    _save_checkpoint(tmp_path, tie_word_embeddings=True)
    _update_config(tmp_path / "config.json", torchscript=True)
    independent = load_file(tmp_path / "model.safetensors")["model.embed_tokens.weight"]

    if _HAS_TORCHSCRIPT_CLONE:
        def replace_head(self):
            self.lm_head.weight = torch.nn.Parameter(independent)

        monkeypatch.setattr(LlamaForCausalLM, "_tie_weights", replace_head, raising=False)
    else:
        def replace_head(self, *args, **kwargs):
            if self.get_input_embeddings().weight.is_meta:
                return
            _ = self.get_input_embeddings().weight.clone()
            self.lm_head.weight = torch.nn.Parameter(independent.clone())

        monkeypatch.setattr(LlamaForCausalLM, "tie_weights", replace_head)
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        _load(tmp_path)


def test_noop_torchscript_tie_does_not_supply_the_head(tmp_path, monkeypatch):
    _save_checkpoint(tmp_path, tie_word_embeddings=True)
    _update_config(tmp_path / "config.json", torchscript=True)
    monkeypatch.setattr(LlamaForCausalLM, "tie_weights", lambda self, *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        _load(tmp_path)


def test_untied_torchscript_checkpoint_requires_the_head(tmp_path):
    _save_checkpoint(tmp_path, tie_word_embeddings=False)
    _update_config(tmp_path / "config.json", torchscript=True)
    assert _drop_keys(tmp_path, "lm_head.weight") == ["lm_head.weight"]
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        _load(tmp_path)
