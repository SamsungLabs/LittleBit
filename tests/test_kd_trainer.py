"""Regression tests for KDTrainer (issue #41). Run with `python -m pytest tests`.

They run a few real Trainer steps offline on CPU with tiny random Llama teacher and student models.
"""
import math
import sys
from pathlib import Path

import torch
from transformers import (LlamaConfig, LlamaForCausalLM, TrainerCallback, TrainingArguments,
                          default_data_collator)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.kd_utils import KDTrainer  # noqa: E402


def _tiny_llama(seed):
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    return LlamaForCausalLM(config)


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

    trainer.train()

    assert len(student_kwargs) == 8  # 4 optimizer steps x 2 micro-batches
    assert all("labels" not in kwargs for kwargs in teacher_kwargs + student_kwargs)
    kd_logs = [log for log in recorder.logs if "kd_loss" in log]
    assert [log["global_step"] for log in kd_logs] == [2, 4]
    for log in kd_logs:
        assert "loss" in log
        assert math.isfinite(log["kd_loss"]) and math.isfinite(log["l2l_loss"]) and log["l2l_loss"] > 0
