"""Regression tests for LittleBitModel save / push_to_hub (issue #37). Run with `python -m pytest tests`.

They run offline on CPU with a tiny random Llama; the Hub API is replaced by a fake.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization import hub  # noqa: E402
from quantization.hub import LittleBitModel  # noqa: E402
from quantization.utils.quant_util import apply_littlebit_patch  # noqa: E402

QUANT_KEYS = ["quant_func", "eff_bit", "split_dim", "residual", "kv_factor", "min_split_dim", "quant_mod", "use_itq",
              "itq_n_iter"]
IDS = torch.arange(16).unsqueeze(0)


def _save_checkpoint(save_dir, tie_word_embeddings=False):
    """Save the way main.py saves a trained model."""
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


def _load(path, fold):
    return LittleBitModel.from_pretrained(str(path), torch_dtype=torch.float32, device="cpu", fold=fold)


def _logits(model):
    with torch.no_grad():
        return model(IDS).logits


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
@pytest.mark.parametrize("fold", [True, False])
def test_save_pretrained_round_trips(tmp_path, tie_word_embeddings, fold):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _save_checkpoint(src, tie_word_embeddings)
    model = _load(src, fold)

    model.save_pretrained(out)

    config = json.loads((out / "config.json").read_text())
    assert "auto_map" not in config
    assert config["eff_bit"] == 1.0
    assert json.loads((out / "littlebit_config.json").read_text())["eff_bit"] == 1.0
    assert torch.equal(_logits(_load(out, fold)), _logits(model))


def test_tokenizer_files_come_from_the_source_directory(tmp_path, monkeypatch):
    src, out, cwd = tmp_path / "src", tmp_path / "out", tmp_path / "cwd"
    src.mkdir()
    cwd.mkdir()
    _save_checkpoint(src)
    (src / "tokenizer_config.json").write_text('{"from": "source"}')
    (cwd / "tokenizer_config.json").write_text('{"from": "cwd"}')
    monkeypatch.chdir(cwd)

    _load(src, fold=True).save_pretrained(out)

    assert json.loads((out / "tokenizer_config.json").read_text()) == {"from": "source"}


class _FakeHfApi:
    uploads = []

    def __init__(self, token=None):
        self.token = token

    def upload_folder(self, *, repo_id, folder_path, **kwargs):
        copy = Path(self.uploads_dir) / repo_id.replace("/", "--")
        shutil.copytree(folder_path, copy)
        self.uploads.append({"repo_id": repo_id, "dir": copy, **kwargs})
        return f"https://huggingface.co/{repo_id}/commit/fake"


def test_push_to_hub_uploads_the_prepared_directory(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    _save_checkpoint(src)
    _FakeHfApi.uploads, _FakeHfApi.uploads_dir = [], str(tmp_path / "uploaded")
    monkeypatch.setattr(hub, "HfApi", _FakeHfApi)
    monkeypatch.setattr(hub, "create_repo", lambda *args, **kwargs: None)
    model = _load(src, fold=True)

    url = model.push_to_hub("user/littlebit-tiny", commit_message="test push")

    assert url == "https://huggingface.co/user/littlebit-tiny/commit/fake"
    (upload,) = _FakeHfApi.uploads
    assert upload["commit_message"] == "test push"
    readme = (upload["dir"] / "README.md").read_text()
    assert "littlebit" in readme and "AutoModelForCausalLM" not in readme
    assert torch.equal(_logits(_load(upload["dir"], fold=True)), _logits(model))
