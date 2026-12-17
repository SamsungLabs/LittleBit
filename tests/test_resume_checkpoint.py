"""Regression test for resumable training checkpoints. Run with `python -m pytest tests`.

It runs a few real KDTrainer steps offline on CPU with a tiny random Llama teacher and a LittleBit student.
"""
import argparse
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM, TrainerCallback, TrainingArguments, default_data_collator
from transformers.trainer_utils import get_last_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization.utils.quant_util import apply_littlebit_patch  # noqa: E402
from utils.kd_utils import KDTrainer  # noqa: E402

QUANT_ARGS = dict(model_id="tiny", quant_func="STEBinary", quant_mod="LittleBitLinear", residual=True,
                  split_dim=1024, eff_bit=1.0, kv_factor=1.0, min_split_dim=8, use_itq=False, itq_n_iter=50)


def _tiny_llama(seed):
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    return LlamaForCausalLM(config)


class _StopAt(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            control.should_training_stop = True


def _train(output_dir, resume_from_checkpoint=None, callbacks=()):
    torch.manual_seed(2)
    ids = torch.randint(0, 128, (16, 16))
    dataset = [{"input_ids": row, "attention_mask": torch.ones_like(row)} for row in ids]
    args = TrainingArguments(output_dir=str(output_dir), max_steps=4, save_strategy="steps", save_steps=2,
                             per_device_train_batch_size=2, learning_rate=1e-2, report_to=[], use_cpu=True,
                             disable_tqdm=True)
    student = apply_littlebit_patch(_tiny_llama(1), argparse.Namespace(**QUANT_ARGS), do_train=True)
    trainer = KDTrainer(teacher_model=_tiny_llama(0).eval(), l2l_loss_scale=10.0, model=student, args=args,
                        train_dataset=dataset, data_collator=default_data_collator, callbacks=list(callbacks))
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    return student


def test_resume_continues_from_the_trained_latents(tmp_path):
    expected = _train(tmp_path / "full")

    _train(tmp_path / "split", callbacks=[_StopAt(2)])
    checkpoint = get_last_checkpoint(str(tmp_path / "split"))
    assert checkpoint.endswith("checkpoint-2")
    saved = load_file(str(Path(checkpoint) / "model.safetensors"))
    assert "model.layers.0.self_attn.q_proj.U_R" in saved
    assert not any(key.endswith("_packed") for key in saved)

    resumed = _train(tmp_path / "split", resume_from_checkpoint=checkpoint)

    for (name, param), (_, expected_param) in zip(resumed.named_parameters(), expected.named_parameters()):
        torch.testing.assert_close(param, expected_param, rtol=0, atol=0, msg=name)
    # Outside checkpointing, state_dict() still packs the binary factors for the final model.
    assert "model.layers.0.self_attn.q_proj.U_packed" in resumed.state_dict()
