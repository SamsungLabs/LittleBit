import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import Trainer


class KDTrainer(Trainer):
    def __init__(self, teacher_model, l2l_loss_scale, *args, **kwargs):
        # Running sums of the two loss terms since the last log, reported on the logging_steps schedule.
        self._kd_log_sums = None
        self._kd_log_count = 0
        super(KDTrainer, self).__init__(*args, **kwargs)
        # compute_loss ignores num_items_in_batch, so let Trainer normalize the loss by gradient_accumulation_steps.
        self.model_accepts_loss_kwargs = False

        self.teacher_model = teacher_model
        # self.teacher_model = self.teacher_model.eval()
        self.l2l_loss_scale = l2l_loss_scale

    def _save_checkpoint(self, model, trial):
        # Resumable checkpoints must hold the full-precision latent weights, not the packed signs
        # used for the final model; otherwise --resume restarts from untrained latents.
        from quantization.modules.littlebit import LittleBitLinear

        with LittleBitLinear.unpacked_state_dict():
            return super()._save_checkpoint(model, trial)

    @staticmethod
    def _kl_sum(student_logits, teacher_logits):
        model_output_log_prob = F.log_softmax(student_logits, dim=-1)
        real_output_soft = F.softmax(teacher_logits, dim=-1)
        return F.kl_div(model_output_log_prob, real_output_soft, reduction="sum")

    def ce_loss(self, student_logits, teacher_logits, chunk_size=256):
        # Same value as F.kl_div(..., reduction="batchmean"), but computed over chunks of sequence
        # positions with activation checkpointing, so the full (seq x vocab) softmax / KL tensors
        # are never held in memory at once. Cuts peak VRAM by several hundred MB on small GPUs.
        total = 0
        for i in range(0, student_logits.size(1), chunk_size):
            total = total + torch.utils.checkpoint.checkpoint(
                self._kl_sum,
                student_logits[:, i:i + chunk_size],
                teacher_logits[:, i:i + chunk_size],
                use_reentrant=False,
            )
        return total / student_logits.size(0)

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
