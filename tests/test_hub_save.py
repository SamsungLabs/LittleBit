"""Regression tests for LittleBitModel save / push_to_hub (issue #37). Run with `python -m pytest tests`.

They run offline on CPU with a tiny random Llama. The SDK builds the upload against a local repository fixture.
"""
import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path
from threading import Event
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
    named = src / "chat_templates"
    named.mkdir()
    (named / "tools.jinja").write_text("tool template")
    (named / "notes.txt").write_text("private")
    monkeypatch.chdir(tmp_path)
    model = _load("src", fold=True)
    monkeypatch.chdir(src)
    out = tmp_path / "export"
    model.save_pretrained(out)
    saved = AutoTokenizer.from_pretrained(out)
    assert saved.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=False) == "hello"
    assert (out / "added_tokens.json").read_bytes() == (src / "added_tokens.json").read_bytes()
    assert (out / "chat_templates" / "tools.jinja").read_text() == "tool template"
    assert not (out / "chat_templates" / "notes.txt").exists()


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
    monkeypatch.setattr(HfApi, "_validate_yaml", create_autospec(HfApi._validate_yaml))

    def model_info(api, repo_id, *, revision=None, expand=None):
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
                          commit_description="", oid="fake",
                          pr_url=f"{url}/discussions/1" if kwargs.get("create_pr") else None)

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
    (repo / "old.log").write_text("keep")
    (destination / "old.log").write_text("remove")
    local = tmp_path / "local"
    local.mkdir()
    for name in ["training_args.bin", "tokenizer.json"]:
        (local / name).write_bytes(b"local only")
    src = tmp_path / "src"
    src.mkdir()
    _save_checkpoint(src)
    model = _load(src, fold=True)

    result = model.push_to_hub("littlebit-tiny", commit_message="test push", local_dir=local,
                               path_in_repo="export", create_pr=True, delete_patterns="*.log",
                               **{revision_option: "release"})

    assert result.commit_url == "https://huggingface.co/user/littlebit-tiny/commit/fake"
    assert result.pr_revision == "refs/pr/1"
    assert result.commit_message == "test push"
    assert commits.call_count == 1
    assert info.call_args.kwargs["revision"] == commits.call_args.kwargs["revision"] == "release"
    assert commits.call_args.kwargs["create_pr"] is True
    assert commits.call_args.kwargs["parent_commit"] == "a" * 40
    assert not index.exists()
    assert not any((destination / shard).exists() for shard in old_shards)
    assert outside.read_bytes() == user_weights.read_bytes() == b"keep"
    assert (repo / "old.log").read_text() == "keep"
    assert not (destination / "old.log").exists()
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
    (repo / "reports").mkdir()
    (repo / "reports" / "old.txt").write_text("old")
    (repo / ".gitattributes").write_text("keep")
    src = tmp_path / "src"
    src.mkdir()
    _save_checkpoint(src, seed=1)
    _load(src, fold=True).push_to_hub("littlebit-tiny", delete_patterns=["reports/*.txt", ".gitattributes"], **filters)
    assert (repo / "README.md").is_file()
    assert not (repo / "reports" / "old.txt").exists()
    assert (repo / ".gitattributes").read_text() == "keep"
    assert {file: file.read_bytes() for file in repo.glob("model*")} == weights


def test_tokenizer_replacement_removes_superseded_raw_template(tmp_path, remote):
    repo, _, _ = remote
    src, local = tmp_path / "src", tmp_path / "export"
    src.mkdir()
    local.mkdir()
    _save_checkpoint(src)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"hello": 0})))
    tokenizer.chat_template = "{{ messages[0].content }}"
    tokenizer.save_pretrained(src)
    raw_template = src / "chat_template.jinja"
    if raw_template.exists():
        # transformers 5.x writes chat_template.jinja by default; inline it to test inline-template replacement.
        raw_template.unlink()
        tok_config_path = src / "tokenizer_config.json"
        tok_config = json.loads(tok_config_path.read_text(encoding="utf-8"))
        tok_config["chat_template"] = tokenizer.chat_template
        tok_config_path.write_text(json.dumps(tok_config), encoding="utf-8")
    assert not raw_template.exists()
    model = _load(src, fold=True)
    for destination in [local, repo]:
        (destination / "chat_template.jinja").write_text("stale")
        (destination / "custom.jinja").write_text("keep")

    model.save_pretrained(tmp_path / "mixin", push_to_hub=True, repo_id="littlebit-tiny", allow_patterns="README.md")
    assert (repo / "chat_template.jinja").read_text() == "stale"
    model.save_pretrained(local)
    model.push_to_hub("littlebit-tiny")
    for destination in [local, repo]:
        assert not (destination / "chat_template.jinja").exists()
        saved = AutoTokenizer.from_pretrained(destination)
        assert saved.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=False) == "hello"
        assert (destination / "custom.jinja").read_text() == "keep"


def test_sharded_export_replaces_single_file(tmp_path, remote, monkeypatch):
    repo, _, _ = remote
    _save_checkpoint(repo, seed=1)
    _save_checkpoint(tmp_path)
    model = _load(tmp_path, fold=True)
    monkeypatch.setattr(model.model, "save_pretrained", partial(model.model.save_pretrained, max_shard_size="20KB"))
    model.push_to_hub("littlebit-tiny", local_dir=tmp_path)
    for destination in [tmp_path, repo]:
        assert not (destination / "model.safetensors").exists()
        index = json.loads((destination / "model.safetensors.index.json").read_text())
        assert len(set(index["weight_map"].values())) > 1
        assert torch.equal(_logits(_load(destination, fold=True)), _logits(model))


@pytest.mark.parametrize("filters", [
    {"ignore_patterns": "*.safetensors"},
    {"allow_patterns": "*.safetensors"},
    {"allow_patterns": "model-00001-of-*.safetensors", "delete_patterns": "*"},
    {"ignore_patterns": "model-00001-of-*.safetensors"},
])
def test_partial_sharded_upload_leaves_remote_untouched(tmp_path, remote, monkeypatch, filters):
    repo, _, commits = remote
    destination = repo / "export"
    destination.mkdir()
    _save_checkpoint(destination, seed=1)
    before = {p.name: p.read_bytes() for p in destination.iterdir()}
    _save_checkpoint(tmp_path)
    model = _load(tmp_path, fold=True)
    monkeypatch.setattr(model.model, "save_pretrained", partial(model.model.save_pretrained, max_shard_size="20KB"))

    with pytest.raises(ValueError, match="partial checkpoint"):
        model.push_to_hub("littlebit-tiny", path_in_repo="export", **filters)

    commits.assert_not_called()
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == before


@pytest.mark.parametrize("delete_patterns", [None, "model.safetensors"])
def test_sharded_metadata_upload_honors_explicit_deletions(tmp_path, remote, monkeypatch, delete_patterns):
    repo, _, commits = remote
    _save_checkpoint(repo, seed=1)
    weight = repo / "model.safetensors"
    before = weight.read_bytes()
    _save_checkpoint(tmp_path)
    model = _load(tmp_path, fold=True)
    monkeypatch.setattr(model.model, "save_pretrained", partial(model.model.save_pretrained, max_shard_size="20KB"))

    model.push_to_hub("littlebit-tiny", ignore_patterns=["*.safetensors", "*.safetensors.index.json"],
                      delete_patterns=delete_patterns)

    commits.assert_called_once()
    assert (repo / "README.md").is_file()
    assert not (repo / "model.safetensors.index.json").exists()
    if delete_patterns:
        assert not weight.exists()
    else:
        assert weight.read_bytes() == before


def test_conflicting_branch_and_revision_fail_before_saving(tmp_path, remote):
    _save_checkpoint(tmp_path)
    model = _load(tmp_path, fold=True)
    with pytest.raises(ValueError, match="branch and revision"):
        model.push_to_hub("littlebit-tiny", branch="a", revision="b", local_dir=tmp_path / "export")
    hub.create_repo.assert_not_called()
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("fail", [False, True])
def test_async_upload_owns_staged_files_until_commit_finishes(tmp_path, remote, fail):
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
        if fail:
            raise RuntimeError("commit failed")
        return original(*args, **kwargs)

    commits.mock.side_effect = delayed
    model = _load(tmp_path, fold=True)
    local = tmp_path / "local"
    future = model.push_to_hub("littlebit-tiny", run_as_future=True, local_dir=local)
    try:
        assert started.wait(10)
        assert (stages[0] / "model.safetensors").is_file()
        (local / "model.safetensors").write_bytes(b"local edits")
    finally:
        release.set()
    if fail:
        with pytest.raises(RuntimeError, match="commit failed"):
            future.result(timeout=10)
    else:
        assert future.result(timeout=10).oid == "fake"
        assert torch.equal(_logits(_load(repo, fold=True)), _logits(model))
    assert not stages[0].exists()


def test_cancel_queued_upload_releases_snapshot(tmp_path, remote, monkeypatch):
    _, _, commits = remote
    _save_checkpoint(tmp_path)
    model = _load(tmp_path, fold=True)
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(hub.tempfile, "tempdir", str(staging))
    release = Event()
    schedule = HfApi.run_as_future

    def queue_after_blocker(api, upload):
        schedule(api, release.wait, 10)
        return schedule(api, upload)

    monkeypatch.setattr(HfApi, "run_as_future", queue_after_blocker)
    try:
        future = model.push_to_hub("littlebit-tiny", run_as_future=True)
        assert any(staging.iterdir())
        assert future.cancel()
        assert not any(staging.iterdir())
        commits.assert_not_called()
    finally:
        release.set()
