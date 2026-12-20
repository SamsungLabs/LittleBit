import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import Trainer


def _kl_sum(student_logits, teacher_logits):
    return F.kl_div(
        F.log_softmax(student_logits, dim=-1),
        F.softmax(teacher_logits, dim=-1),
        reduction="sum",
    )


def _ce_loss(student_logits, teacher_logits, chunk_size=0):
    if chunk_size < 0:
        raise ValueError(f"ce_chunk_size must be >= 0, got {chunk_size}")
    if chunk_size == 0:
        return F.kl_div(
            F.log_softmax(student_logits, dim=-1),
            F.softmax(teacher_logits, dim=-1),
            reduction="batchmean",
        )
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student_logits and teacher_logits must have the same shape, "
            f"got {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    # Chunk flattened tokens with activation checkpointing to avoid holding full (B, T, V)
    # softmax/KL tensors in VRAM; split() avoids per-chunk full-size backward buffers.
    vocab = student_logits.size(-1)
    acc_dtype = torch.promote_types(student_logits.dtype, torch.float32)
    total = None
    for s_chunk, t_chunk in zip(
        student_logits.reshape(-1, vocab).split(chunk_size, dim=0),
        teacher_logits.reshape(-1, vocab).split(chunk_size, dim=0),
        strict=True,
    ):
        chunk_loss = torch.utils.checkpoint.checkpoint(
            _kl_sum, s_chunk, t_chunk, use_reentrant=False, preserve_rng_state=False
        )
        chunk_acc = chunk_loss.to(acc_dtype)
        total = chunk_acc if total is None else total + chunk_acc
    return (total / student_logits.size(0)).to(chunk_loss.dtype)


class KDTrainer(Trainer):
    def __init__(self, teacher_model, l2l_loss_scale, *args, ce_chunk_size=0, **kwargs):
        if ce_chunk_size < 0:
            raise ValueError(f"ce_chunk_size must be >= 0, got {ce_chunk_size}")
        # Running sums of the two loss terms since the last log, reported on the logging_steps schedule.
        self._kd_log_sums = None
        self._kd_log_count = 0
        super(KDTrainer, self).__init__(*args, **kwargs)
        # compute_loss ignores num_items_in_batch, so let Trainer normalize the loss by gradient_accumulation_steps.
        self.model_accepts_loss_kwargs = False

        self.teacher_model = teacher_model
        # self.teacher_model = self.teacher_model.eval()
        self.l2l_loss_scale = l2l_loss_scale
        self.ce_chunk_size = ce_chunk_size

    def _save_checkpoint(self, model, trial):
        # Resumable checkpoints must hold the full-precision latent weights, not the packed signs
        # used for the final model; otherwise --resume restarts from untrained latents.
        from quantization.modules.littlebit import LittleBitLinear

        with LittleBitLinear.unpacked_state_dict():
            return super()._save_checkpoint(model, trial)

    def ce_loss(self, student_logits, teacher_logits, chunk_size=None):
        return _ce_loss(
            student_logits,
            teacher_logits,
            chunk_size=self.ce_chunk_size if chunk_size is None else chunk_size,
        )

    def mse_loss(self, student_logits, teacher_logits):
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            return F.mse_loss(student_logits, teacher_logits)

    # Implement KD functions
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Neither model needs labels: the KD loss uses only logits and hidden states. With labels present,
        # transformers would compute an unused cross-entropy loss and copy the (B, T, vocab) logits to fp32.
        inputs = {k: v for k, v in inputs.items() if k != "labels"}
        inputs["output_hidden_states"] = True

        # Teacher Model Inference (KD)
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**inputs)

        teacher_logits = teacher_outputs.get("logits")
        teacher_reps = teacher_outputs.hidden_states[1:]
        del teacher_outputs

        # Student Model Inference
        outputs = model(**inputs)

        student_logits = outputs.get("logits")
        student_reps = outputs.hidden_states[1:]

        if not return_outputs:
            del outputs

        kd_loss = self.ce_loss(student_logits, teacher_logits)

        l2l_loss = 0
        for student_rep, teacher_rep in zip(student_reps, teacher_reps):
            tmp_loss = self.mse_loss(student_rep, teacher_rep)
            l2l_loss += tmp_loss
        l2l_loss = self.l2l_loss_scale * l2l_loss

        loss = kd_loss + l2l_loss

        if model.training:
            terms = torch.stack([kd_loss.detach().float(), torch.as_tensor(l2l_loss, device=kd_loss.device).detach().float()])
            self._kd_log_sums = terms if self._kd_log_sums is None else self._kd_log_sums + terms
            self._kd_log_count += 1

        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        # Add the mean loss terms to the training log the Trainer writes every logging_steps, instead of
        # calling .item() and the logging callbacks on every micro-batch.
        if "loss" in logs and self._kd_log_count:
            kd_loss, l2l_loss = (self._kd_log_sums / self._kd_log_count).tolist()
            logs = {**logs, "kd_loss": round(kd_loss, 4), "l2l_loss": round(l2l_loss, 4)}
            self._kd_log_sums, self._kd_log_count = None, 0
        super().log(logs, *args, **kwargs)
