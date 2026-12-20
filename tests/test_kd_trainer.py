"""Regression tests for KDTrainer (issue #41). Run with `python -m pytest tests`.

They run a few real Trainer steps offline on CPU with tiny random Llama teacher and student models.
"""
import argparse
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import (LlamaConfig, LlamaForCausalLM, TrainerCallback, TrainingArguments,
                          default_data_collator)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from utils.kd_utils import KDTrainer  # noqa: E402


def _tiny_llama(seed):
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    return LlamaForCausalLM(config)


def _tiny_trainer(tmp_path, ce_chunk_size=0):
    args = TrainingArguments(output_dir=str(tmp_path), report_to=[], use_cpu=True,
                             save_strategy="no", disable_tqdm=True)
    return KDTrainer(teacher_model=_tiny_llama(0).eval(), l2l_loss_scale=10.0, ce_chunk_size=ce_chunk_size,
                     model=_tiny_llama(1), args=args)


def _record_forward_kwargs(model, seen):
    # A pre-hook keeps model.forward's signature, which Trainer inspects to drop unused dataset columns.
    model.register_forward_pre_hook(lambda module, args, kwargs: seen.append(set(kwargs)), with_kwargs=True)


class _LogRecorder(TrainerCallback):
    def __init__(self):
        self.logs = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.logs.append({**(logs or {}), "global_step": state.global_step})


def test_kd_step_skips_labels_and_logs_on_logging_steps(tmp_path):
    teacher, student = _tiny_llama(0).eval(), _tiny_llama(1)
    teacher_kwargs, student_kwargs = [], []
    _record_forward_kwargs(teacher, teacher_kwargs)
    _record_forward_kwargs(student, student_kwargs)
    torch.manual_seed(2)
    ids = torch.randint(0, 128, (16, 16))
    # Same columns as the training datasets in utils/datautils.py, labels included.
    dataset = [{"input_ids": row, "attention_mask": torch.ones_like(row), "labels": row.clone()} for row in ids]
    recorder = _LogRecorder()
    args = TrainingArguments(output_dir=str(tmp_path), max_steps=4, logging_steps=2, per_device_train_batch_size=2,
                             gradient_accumulation_steps=2, learning_rate=1e-4, report_to=[], use_cpu=True,
                             save_strategy="no", disable_tqdm=True)
    trainer = KDTrainer(teacher_model=teacher, l2l_loss_scale=10.0, model=student, args=args, train_dataset=dataset,
                        data_collator=default_data_collator, callbacks=[recorder])
    assert trainer.ce_chunk_size == 0
    kd_terms = []
    orig_ce_loss = trainer.ce_loss

    def record_ce_loss(student_logits, teacher_logits):
        val = orig_ce_loss(student_logits, teacher_logits)
        kd_terms.append(val.detach().float().item())
        return val

    trainer.ce_loss = record_ce_loss

    trainer.train()

    assert len(student_kwargs) == 8  # 4 optimizer steps x 2 micro-batches
    assert all("labels" not in kwargs for kwargs in teacher_kwargs + student_kwargs)
    kd_logs = [log for log in recorder.logs if "kd_loss" in log]
    assert [log["global_step"] for log in kd_logs] == [2, 4]
    expected_kd_means = [sum(kd_terms[:4]) / 4, sum(kd_terms[4:]) / 4]
    for log, expected_kd in zip(kd_logs, expected_kd_means):
        assert "loss" in log
        assert math.isfinite(log["kd_loss"]) and math.isfinite(log["l2l_loss"]) and log["l2l_loss"] > 0
        assert log["kd_loss"] == pytest.approx(expected_kd, abs=1e-4)
        assert log["loss"] == pytest.approx(log["kd_loss"] + log["l2l_loss"], abs=1e-3)


def _unchunked_ce_loss(student_logits, teacher_logits):
    return F.kl_div(F.log_softmax(student_logits, dim=-1), F.softmax(teacher_logits, dim=-1), reduction="batchmean")


@pytest.mark.parametrize("dtype,loss_tol,grad_tol", [
    (torch.float64, dict(atol=1e-12, rtol=1e-12), dict(atol=1e-12, rtol=1e-12)),
    (torch.bfloat16, dict(atol=1e-2, rtol=1e-2), dict(atol=0.0, rtol=0.0)),
])
def test_ce_loss_chunked_matches_unchunked(tmp_path, dtype, loss_tol, grad_tol):
    torch.manual_seed(0)
    s_ref = torch.randn(3, 17, 64, dtype=dtype, requires_grad=True)
    t = torch.randn(3, 17, 64, dtype=dtype)
    s_chunked = s_ref.detach().clone().requires_grad_(True)

    ref_loss = _unchunked_ce_loss(s_ref, t)
    ref_loss.backward()

    trainer = _tiny_trainer(tmp_path, ce_chunk_size=5)
    loss = trainer.ce_loss(s_chunked, t)
    loss.backward()

    torch.testing.assert_close(loss, ref_loss, **loss_tol)
    torch.testing.assert_close(s_chunked.grad, s_ref.grad, **grad_tol)


def test_ce_loss_empty_sequence_and_2d_logits(tmp_path):
    trainer = _tiny_trainer(tmp_path, ce_chunk_size=5)
    s_empty = torch.empty(2, 0, 16, requires_grad=True)
    t_empty = torch.empty(2, 0, 16)
    empty_loss = trainer.ce_loss(s_empty, t_empty)
    ref_empty = _unchunked_ce_loss(s_empty.detach().clone().requires_grad_(True), t_empty)
    assert isinstance(empty_loss, torch.Tensor)
    torch.testing.assert_close(empty_loss.detach(), ref_empty.detach())
    empty_loss.backward()
    assert s_empty.grad is not None and s_empty.grad.shape == s_empty.shape

    torch.manual_seed(1)
    s_2d_ref = torch.randn(4, 17, dtype=torch.float64, requires_grad=True)
    t_2d = torch.randn(4, 17, dtype=torch.float64)
    s_2d = s_2d_ref.detach().clone().requires_grad_(True)

    ref_2d = _unchunked_ce_loss(s_2d_ref, t_2d)
    ref_2d.backward()
    loss_2d = trainer.ce_loss(s_2d, t_2d)
    loss_2d.backward()

    torch.testing.assert_close(loss_2d, ref_2d, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(s_2d.grad, s_2d_ref.grad, atol=1e-12, rtol=1e-12)


def test_ce_loss_rejects_mismatched_shapes(tmp_path):
    trainer = _tiny_trainer(tmp_path, ce_chunk_size=5)
    s = torch.randn(2, 10, 16, requires_grad=True)
    t = torch.randn(4, 5, 16)
    with pytest.raises(ValueError):
        trainer.ce_loss(s, t)


def test_ce_chunk_size_rejects_negative(tmp_path):
    with pytest.raises(ValueError):
        _tiny_trainer(tmp_path / "neg", ce_chunk_size=-1)

    trainer = _tiny_trainer(tmp_path / "valid")
    s = torch.randn(2, 4, 16, requires_grad=True)
    t = torch.randn(2, 4, 16)
    with pytest.raises(ValueError):
        trainer.ce_loss(s, t, chunk_size=-1)


def _extra_saved_storage_bytes(fn, s, t):
    input_ptrs = {s.untyped_storage().data_ptr(), t.untyped_storage().data_ptr()}
    saved = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if ptr not in input_ptrs:
            saved[ptr] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = fn(s, t)
    return loss, sum(saved.values())


def test_ce_loss_default_is_unchunked_and_chunked_avoids_saved_intermediates(tmp_path):
    torch.manual_seed(0)
    s_default = torch.randn(3, 17, 64, requires_grad=True)
    s_chunked = s_default.detach().clone().requires_grad_(True)
    t = torch.randn(3, 17, 64)

    default_trainer = _tiny_trainer(tmp_path / "default")
    chunked_trainer = _tiny_trainer(tmp_path / "chunked", ce_chunk_size=5)

    default_loss, default_bytes = _extra_saved_storage_bytes(default_trainer.ce_loss, s_default, t)
    chunked_loss, chunked_bytes = _extra_saved_storage_bytes(chunked_trainer.ce_loss, s_chunked, t)
    override_loss, override_bytes = _extra_saved_storage_bytes(
        lambda student, teacher: chunked_trainer.ce_loss(student, teacher, chunk_size=0),
        s_default.detach().clone().requires_grad_(True),
        t,
    )

    min_unchunked_bytes = 2 * s_default.numel() * s_default.element_size()
    assert default_bytes >= min_unchunked_bytes
    assert override_bytes >= min_unchunked_bytes
    assert chunked_bytes == 0
    del override_loss

    default_loss.backward()
    chunked_loss.backward()
    assert s_default.grad is not None and torch.isfinite(s_default.grad).all()
    assert s_chunked.grad is not None and torch.isfinite(s_chunked.grad).all()
    torch.testing.assert_close(chunked_loss, default_loss)
    torch.testing.assert_close(s_chunked.grad, s_default.grad)


def test_setup_trainer_forwards_ce_chunk_size_and_runs_chunked_train_step(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert main.get_args().ce_chunk_size == 0
    monkeypatch.setattr(sys, "argv", ["main.py", "--ce_chunk_size", "256"])
    assert main.get_args().ce_chunk_size == 256

    setup_args = TrainingArguments(output_dir=str(tmp_path / "setup"), report_to=[], use_cpu=True,
                                   save_strategy="no", disable_tqdm=True)
    for chunk_size in (0, 256):
        cli_args = argparse.Namespace(l2l_loss_scale=10.0, ce_chunk_size=chunk_size)
        trainer = main.setup_trainer(_tiny_llama(1), _tiny_llama(0).eval(), None, None, setup_args, cli_args)
        assert trainer.ce_chunk_size == chunk_size

    with pytest.raises(ValueError):
        main.setup_trainer(_tiny_llama(1), _tiny_llama(0).eval(), None, None, setup_args,
                           argparse.Namespace(l2l_loss_scale=10.0, ce_chunk_size=-1))

    torch.manual_seed(3)
    ids = torch.randint(0, 128, (4, 16))
    dataset = [{"input_ids": row, "attention_mask": torch.ones_like(row), "labels": row.clone()} for row in ids]
    recorder = _LogRecorder()
    train_args = TrainingArguments(output_dir=str(tmp_path / "chunked_train"), max_steps=2, logging_steps=1,
                                   per_device_train_batch_size=2, learning_rate=1e-3, report_to=[], use_cpu=True,
                                   save_strategy="no", disable_tqdm=True)
    student = _tiny_llama(1)
    lm_head_before = student.lm_head.weight.detach().clone()
    chunked_trainer = KDTrainer(teacher_model=_tiny_llama(0).eval(), l2l_loss_scale=10.0, ce_chunk_size=5,
                                model=student, args=train_args, train_dataset=dataset,
                                data_collator=default_data_collator, callbacks=[recorder])
    chunked_trainer.train()

    kd_logs = [log for log in recorder.logs if "kd_loss" in log]
    assert len(kd_logs) == 2
    assert all(math.isfinite(log["kd_loss"]) and math.isfinite(log["loss"]) for log in kd_logs)
    assert not torch.equal(student.lm_head.weight, lm_head_before)
