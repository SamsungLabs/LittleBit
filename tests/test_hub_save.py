"""Regression tests for LittleBitModel save / push_to_hub (issue #37). Run with `python -m pytest tests`.

They run offline on CPU with a tiny random Llama; the Hub API is replaced by a fake.
"""
import argparse
import json
import os
import sys
from threading import Event
from pathlib import Path
from unittest.mock import create_autospec

import pytest
import torch
from huggingface_hub import CommitInfo, CommitOperationAdd, CommitOperationDelete, HfApi, ModelInfo, RepoUrl
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization import hub  # noqa: E402
from quantization.hub import LittleBitModel  # noqa: E402
from quantization.utils.quant_util import apply_littlebit_patch  # noqa: E402

QUANT_KEYS = ["quant_func", "eff_bit", "split_dim", "residual", "kv_factor", "min_split_dim", "quant_mod", "use_itq",
              "itq_n_iter"]
IDS = torch.arange(16).unsqueeze(0)


def _save_checkpoint(save_dir, tie_word_embeddings=False, max_shard_size="5GB", seed=0):
    """Save the way main.py saves a trained model."""
    torch.manual_seed(seed)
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
                          safe_serialization=True, max_shard_size=max_shard_size)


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


def test_tokenizer_round_trip_after_chdir(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    _save_checkpoint(src)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"hello": 0})))
    tokenizer.chat_template = "{{ messages[0].content }}"
    tokenizer.save_pretrained(src, save_raw_chat_template=True)
    (src / "added_tokens.json").write_text('{"<extra>": 1}')
    monkeypatch.chdir(tmp_path)
    model = _load("src", fold=True)
    monkeypatch.chdir(src)
    out = tmp_path / "export"
    model.save_pretrained(out)
    saved = AutoTokenizer.from_pretrained(out)
    assert saved.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=False) == "hello"
    assert (out / "added_tokens.json").read_bytes() == (src / "added_tokens.json").read_bytes()


def test_save_replaces_sharded_weights_in_place(tmp_path):
    _save_checkpoint(tmp_path, max_shard_size="20KB")
    index = tmp_path / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values())
    sidecar = tmp_path / "model-backup-00001-of-00002.safetensors"
    sidecar.write_bytes(b"user weights")
    model = _load(tmp_path, fold=True)

    model.save_pretrained(tmp_path)

    assert not index.exists()
    assert not any((tmp_path / shard).exists() for shard in shards)
    assert sidecar.read_bytes() == b"user weights"
    assert torch.equal(_logits(_load(tmp_path, fold=True)), _logits(model))


@pytest.fixture
def remote(tmp_path, monkeypatch):
    repo = tmp_path / "remote"
    repo.mkdir()
    url = RepoUrl("https://huggingface.co/user/littlebit-tiny")
    monkeypatch.setattr(hub, "create_repo", create_autospec(hub.create_repo, return_value=url))

    def model_info(api, repo_id, *, revision=None):
        assert repo_id == url.repo_id
        return ModelInfo(id=repo_id, sha="a" * 40, siblings=[
            {"rfilename": path.relative_to(repo).as_posix()} for path in repo.rglob("*") if path.is_file()
        ])

    def commit(api, repo_id, operations, *, commit_message, **kwargs):
        assert repo_id == url.repo_id
        for op in operations:
            dest = repo / op.path_in_repo
            if isinstance(op, CommitOperationDelete):
                dest.unlink()
            else:
                assert isinstance(op, CommitOperationAdd)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with op.as_file() as f:
                    dest.write_bytes(f.read())
        return CommitInfo(commit_url=f"{url}/commit/fake", commit_message=commit_message,
                          commit_description="", oid="fake")

    info = create_autospec(HfApi.model_info, side_effect=model_info)
    commits = create_autospec(HfApi.create_commit, side_effect=commit)
    monkeypatch.setattr(HfApi, "model_info", info)
    monkeypatch.setattr(HfApi, "create_commit", commits)
    return repo, info, commits


@pytest.mark.parametrize("revision_option", ["branch", "revision"])
def test_push_to_hub_uploads_the_prepared_directory(tmp_path, remote, revision_option):
    repo, info, commits = remote
    destination = repo / "export"
    destination.mkdir()
    _save_checkpoint(destination, max_shard_size="20KB", seed=1)
    index = destination / "model.safetensors.index.json"
    old_shards = set(json.loads(index.read_text())["weight_map"].values())
    user_weights = destination / "model-backup-00001-of-00002.safetensors"
    user_weights.write_bytes(b"keep")
    outside = repo / index.name
    outside.write_bytes(b"keep")
    local = tmp_path / "local"
    local.mkdir()
    for name in ["training_args.bin", "tokenizer.json"]:
        (local / name).write_bytes(b"local only")
    src = tmp_path / "src"
    src.mkdir()
    _save_checkpoint(src)
    model = _load(src, fold=True)

    result = model.push_to_hub("littlebit-tiny", commit_message="test push", local_dir=local,
                               path_in_repo="export", create_pr=True, **{revision_option: "release"})

    assert result.commit_url == "https://huggingface.co/user/littlebit-tiny/commit/fake"
    assert result.commit_message == "test push"
    assert commits.call_count == 1
    assert info.call_args.kwargs["revision"] == commits.call_args.kwargs["revision"] == "release"
    assert commits.call_args.kwargs["create_pr"] is True
    assert not index.exists()
    assert not any((destination / shard).exists() for shard in old_shards)
    assert outside.read_bytes() == user_weights.read_bytes() == b"keep"
    for name in ["training_args.bin", "tokenizer.json"]:
        assert (local / name).read_bytes() == b"local only"
        assert not (destination / name).exists()
    readme = (destination / "README.md").read_text()
    assert 'from_pretrained("user/littlebit-tiny")' in readme and "AutoModelForCausalLM" not in readme
    assert (local / "README.md").read_text() == readme
    assert torch.equal(_logits(_load(destination, fold=True)), _logits(model))


@pytest.mark.parametrize("filters", [{"allow_patterns": "README.md"}, {"ignore_patterns": "*.safetensors"}])
def test_filtered_push_preserves_remote_checkpoint(tmp_path, remote, filters):
    repo, _, _ = remote
    _save_checkpoint(repo, max_shard_size="20KB")
    weights = {file: file.read_bytes() for file in repo.glob("model*")}
    src = tmp_path / "src"
    src.mkdir()
    _save_checkpoint(src, seed=1)
    _load(src, fold=True).push_to_hub("littlebit-tiny", **filters)
    assert (repo / "README.md").is_file()
    assert {file: file.read_bytes() for file in repo.glob("model*")} == weights


def test_async_upload_owns_staged_files_until_commit_finishes(tmp_path, remote, monkeypatch):
    repo, _, commits = remote
    _save_checkpoint(tmp_path)
    started, release = Event(), Event()
    original = commits.mock.side_effect
    stages = []

    def delayed(*args, **kwargs):
        operations = kwargs["operations"]
        stages.append(Path(next(op.path_or_fileobj for op in operations if isinstance(op, CommitOperationAdd))).parent)
        started.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    commits.mock.side_effect = delayed
    model = _load(tmp_path, fold=True)
    future = model.push_to_hub("littlebit-tiny", run_as_future=True)
    try:
        assert started.wait(10)
        assert (stages[0] / "model.safetensors").is_file()
    finally:
        release.set()
    assert future.result(timeout=10).oid == "fake"
    assert not stages[0].exists()
    assert torch.equal(_logits(_load(repo, fold=True)), _logits(model))
