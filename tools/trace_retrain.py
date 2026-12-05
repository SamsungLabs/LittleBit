"""Capture per-rank Llama-2 retraining traces with torchrun --nproc-per-node=4."""

import argparse
from contextlib import ExitStack
from functools import wraps
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
WARMUP_RATIO = 0.02
FACTOR = "q_proj.U"
INITIALIZATION = "initialization"
STEP_STAGES = {
    "input": ("input_ids", "attention_mask"),
    "teacher_sdpa_inputs": ("q", "k", "v"),
    "teacher_sdpa_forward": ("output",),
    "student_sdpa_inputs": ("q", "k", "v"),
    "student_sdpa_forward": ("output",),
    "loss": ("combined_loss",),
    "sdpa_backward": ("q", "k", "v", "output", "d_output", "dq", "dk", "dv"),
    "zero3_gradient": (FACTOR,),
    "zero3_update": ("lr_before", "master_before", "master_after", "lr_after"),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def model_weights_digest(directory):
    files = sorted(directory.glob("model*.safetensors"))
    if not files:
        files = sorted(directory.glob("pytorch_model*.bin"))
    require(files, f"No model weight files in {directory}")
    files += sorted(directory.glob("*.index.json"))
    manifest = []
    for path in files:
        with path.open("rb") as stream:
            manifest.append((path.name, hashlib.file_digest(stream, "sha256").hexdigest()))
    return sha256(json.dumps(manifest).encode("utf-8"))


def tensor_value(tensor):
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return {
        "sha256": sha256(data.numpy()),
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="Local immutable model snapshot")
    parser.add_argument("--dataset-dir", required=True, type=Path, help="Full packed Dataset.save_to_disk directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for rank JSON traces")
    parser.add_argument("--steps", type=int, default=4, help="Stop after this many optimizer steps")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Run a small fixture under torchrun with Gloo")
    args = parser.parse_args()
    if args.steps < 1 or args.layer < 0:
        parser.error("--steps must be positive and --layer must be nonnegative")
    args.output_dir = args.output_dir.resolve()
    for name in ("model_dir", "dataset_dir"):
        path = getattr(args, name).resolve()
        if not path.is_dir() or args.output_dir.is_relative_to(path):
            parser.error(f"{name} must exist and must not contain the output directory")
        setattr(args, name, path)
    return args


def training_args(main, options, student_config):
    argv = [
        "main.py", "--model_id", str(options.model_dir), "--ds_config_path", str(student_config),
        "--num_train_epochs", "5", "--per_device_train_batch_size", "4", "--lr", "4e-5",
        "--warmup_ratio", str(WARMUP_RATIO), "--quant_func", "SmoothSign", "--residual", "True",
    ]
    with patch.object(sys, "argv", argv):
        args = main.get_args()
    args.report = []
    return args


def build_trainer_args(main, args, options):
    cls = main.TrainingArguments

    def compatible_args(**kwargs):
        if "warmup_ratio" not in inspect.signature(cls).parameters:
            kwargs["warmup_steps"] = kwargs.pop("warmup_ratio")
        if options.cpu:
            kwargs.update(use_cpu=True, dataloader_pin_memory=False)
        return cls(**kwargs, disable_tqdm=True)

    with patch.object(main, "TrainingArguments", compatible_args):
        return main.get_training_arguments(args, str(options.output_dir))


class Trace:
    def __init__(self, trainer, patches, settings):
        self.trainer = trainer
        self.patches = patches
        self.settings = settings
        self.rows = {}
        self.in_kd_forward = False
        self.backward_calls = set()

    @property
    def step(self):
        return self.trainer.state.global_step + 1

    def add(self, step, stage, name, value, detail=None):
        key = step, stage, name
        require(key not in self.rows, f"Duplicate trace measurement {key}")
        row = dict(step=step, stage=stage, name=name, value=value)
        if detail is not None:
            row["detail"] = detail
        self.rows[key] = row

    def observe_loss(self, compute_loss):
        @wraps(compute_loss)
        def observed(model, inputs, *args, **kwargs):
            step = self.step
            input_ids, mask = inputs["input_ids"], inputs.get("attention_mask")
            if not self.settings["cpu"]:
                require(tuple(input_ids.shape) == (4, 2048), f"Expected a [4, 2048] batch at step {step}")
                require(mask is None or (mask.shape == input_ids.shape and bool((mask == 1).all())),
                        f"Expected an unmasked batch at step {step}")
            self.add(step, "input", "input_ids", tensor_value(input_ids))
            self.add(step, "input", "attention_mask", 0 if mask is None else tensor_value(mask),
                     {"present": mask is not None})
            self.in_kd_forward = True
            try:
                result = compute_loss(model, inputs, *args, **kwargs)
            finally:
                self.in_kd_forward = False
            loss = result[0] if isinstance(result, tuple) else result
            self.add(step, "loss", "combined_loss", float(loss.detach()))
            return result

        return observed

    def watch_attention(self, attention, role):
        forward = attention.forward
        sdpa = torch.nn.functional.scaled_dot_product_attention

        @wraps(forward)
        def observed_forward(*args, **kwargs):
            with patch.object(torch.nn.functional, "scaled_dot_product_attention", observed_sdpa):
                return forward(*args, **kwargs)

        def observed_sdpa(query, key, value, *args, **kwargs):
            step, original = self.step, self.in_kd_forward
            output = sdpa(query, key, value, *args, **kwargs)
            tensors = dict(q=query, k=key, v=value, output=output)
            backward = role == "student" and output.requires_grad and step not in self.backward_calls
            if original or backward:
                values = {name: tensor_value(tensor) for name, tensor in tensors.items()}
                call = dict(zip(("attn_mask", "dropout_p", "is_causal"), args)) | kwargs
                mask = call.get("attn_mask")
                detail = dict(
                    attn_mask=None if mask is None else tensor_value(mask),
                    dropout_p=call.get("dropout_p", 0.0), is_causal=bool(call.get("is_causal", False)),
                    scale=call.get("scale"), enable_gqa=call.get("enable_gqa", False),
                    grad_enabled=torch.is_grad_enabled(),
                )
            if original:
                for name in ("q", "k", "v"):
                    self.add(step, f"{role}_sdpa_inputs", name, values[name], detail if name == "q" else None)
                self.add(step, f"{role}_sdpa_forward", "output", values["output"])
            if backward:
                self.backward_calls.add(step)
                backward_detail = detail | {"recomputed": not original}
                for name, tensor in tensors.items():
                    self.add(step, "sdpa_backward", name, values[name], backward_detail if name == "q" else None)
                    require(tensor.requires_grad, f"Missing SDPA autograd edge for {name} at step {step}")
                    gradient_name = "d_output" if name == "output" else f"d{name}"
                    tensor.register_hook(self.gradient_hook(step, gradient_name))
            return output

        self.patches.enter_context(patch.object(attention, "forward", observed_forward))

    def gradient_hook(self, step, name):
        def capture(gradient):
            self.add(step, "sdpa_backward", name, tensor_value(gradient))

        return capture

    def watch_engine(self, state, teacher, student):
        from deepspeed.runtime.engine import DeepSpeedEngine
        from deepspeed.utils import safe_get_local_fp32_param, safe_get_local_grad

        engine = self.trainer.model_wrapped
        require(isinstance(engine, DeepSpeedEngine) and engine.zero_optimization_stage() == 3
                and teacher.zero_optimization_stage() == 3, "Teacher and student must use DeepSpeed ZeRO-3")
        device_type = "cpu" if self.settings["cpu"] else "cuda"
        require(engine.device.type == teacher.device.type == device_type
                and engine.bfloat16_enabled() and teacher.bfloat16_enabled(),
                f"Expected BF16 teacher and student engines on {device_type}")
        optimizer = type(engine.optimizer.optimizer).__name__
        require(device_type == "cpu" or optimizer == "DeepSpeedCPUAdam", f"Unexpected ZeRO-3 optimizer {optimizer}")
        require(engine.gradient_accumulation_steps() == 1, "Expected one microbatch per optimizer step")

        planned = state.max_steps
        warmup = math.ceil(WARMUP_RATIO * planned)
        args = self.trainer.args
        configured = args.hf_deepspeed_config.config["scheduler"]["params"]
        scheduler = engine.lr_scheduler
        require(args.get_warmup_steps(planned) == configured["warmup_num_steps"] == warmup
                and configured["total_num_steps"] == scheduler.total_num_steps == planned
                and scheduler.warmup_num_steps == max(2, warmup),
                "Trainer and DeepSpeed must use the five-epoch plan with 2% warmup")
        require(self.settings["steps"] <= planned, f"The five-epoch plan only has {planned} steps")
        self.settings.update(
            planned_steps=planned, warmup_steps=warmup, deepspeed_warmup_steps=scheduler.warmup_num_steps,
            optimizer=optimizer, scheduler=type(scheduler).__name__,
            batch_size=engine.train_batch_size(), per_device_train_batch_size=engine.train_micro_batch_size_per_gpu(),
            gradient_accumulation_steps=engine.gradient_accumulation_steps(),
        )
        factor = student.q_proj.U

        def master_shard():
            master = safe_get_local_fp32_param(factor)
            require(master is not None and master.numel() > 0 and master.dtype == torch.float32,
                    f"Missing local FP32 master shard for {FACTOR}")
            return tensor_value(master)

        def lr():
            rates = engine.get_lr()
            require(rates and all(rate == rates[0] for rate in rates), "Expected a common optimizer LR")
            return float(rates[0])

        self.add(0, INITIALIZATION, "master_shard", master_shard(), {"parameter": FACTOR})
        engine_step = engine.step

        @wraps(engine_step)
        def observed_step(*args, **kwargs):
            step = self.step
            require(engine.is_gradient_accumulation_boundary(), f"Expected optimizer update at step {step}")
            grad = safe_get_local_grad(factor)
            require(grad is not None and grad.numel() > 0, f"Missing local gradient for {FACTOR} at step {step}")
            self.add(step, "zero3_gradient", FACTOR, tensor_value(grad))
            self.add(step, "zero3_update", "lr_before", lr())
            self.add(step, "zero3_update", "master_before", master_shard())
            result = engine_step(*args, **kwargs)
            self.add(step, "zero3_update", "master_after", master_shard())
            self.add(step, "zero3_update", "lr_after", lr())
            return result

        self.patches.enter_context(patch.object(engine, "step", observed_step))

    def validate_step(self, step):
        missing = [(stage, name) for stage, names in STEP_STAGES.items() for name in names
                   if (step, stage, name) not in self.rows]
        require(not missing, f"Incomplete trace at step {step}: {missing}")

    def measurements(self):
        yield self.rows[0, INITIALIZATION, "master_shard"]
        for step in range(1, self.settings["steps"] + 1):
            for stage, names in STEP_STAGES.items():
                for name in names:
                    yield self.rows[step, stage, name]


def run(options):
    import accelerate
    import deepspeed
    import datasets
    import torch.distributed as dist
    import transformers

    sys.path.insert(0, str(ROOT))
    import main

    rank, world, local_rank = (int(os.environ[key]) for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    backend = "gloo" if options.cpu else "nccl"
    if not options.cpu:
        require(world == 4 and 0 <= local_rank < 4 and torch.cuda.device_count() >= 4,
                "Launch on one machine with four CUDA ranks")
        torch.cuda.set_device(local_rank)
        require(torch.cuda.is_bf16_supported(including_emulation=False), "CUDA rank must support native BF16")
    dist.init_process_group(backend)
    try:
        with ExitStack() as init:
            if options.cpu:
                init.enter_context(patch("deepspeed.comm.torch.build_shm_op", return_value=None))
            deepspeed.init_distributed(dist_backend=backend, auto_mpi_discovery=False)
        if not options.cpu:
            placement = [None] * world
            dist.all_gather_object(placement, (socket.gethostname(), local_rank))
            require(len({host for host, _ in placement}) == 1 and {gpu for _, gpu in placement} == set(range(4)),
                    "Expected four distinct local CUDA ranks on one machine")
        trace_training(main, transformers, deepspeed, accelerate, datasets, dist, options, rank, world)
    finally:
        dist.destroy_process_group()


def trace_training(main, transformers, deepspeed, accelerate, datasets, dist, options, rank, world):
    student_config = ROOT / "configs/zero3.json"
    teacher_config = ROOT / "configs/zero3_inference.json"
    config_bytes = (options.model_dir / "config.json").read_bytes()
    config = json.loads(config_bytes)
    require(config["model_type"] == "llama" and 0 <= options.layer < config["num_hidden_layers"],
            "Choose an existing Llama attention layer")
    if not options.cpu:
        architecture = tuple(config[key] for key in
                             ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "hidden_size"))
        require(architecture == (32, 32, 32, 4096) and config.get("head_dim", 128) == 128,
                "Expected Llama-2-7B with 32 layers, 32 Q/KV heads, and hidden size 4096")
    dataset = datasets.load_from_disk(str(options.dataset_dir))
    require(isinstance(dataset, datasets.Dataset) and len(dataset) > 0 and "input_ids" in dataset.column_names,
            "Expected a nonempty prepacked datasets.Dataset with input_ids")
    if rank == 0:
        options.output_dir.mkdir(parents=True)
    dist.barrier()

    weights_digest = [None]
    if not options.cpu:
        if rank == 0:
            weights_digest[0] = model_weights_digest(options.model_dir)
        dist.broadcast_object_list(weights_digest, src=0)

    args = training_args(main, options, student_config)
    main.set_seed(args.seed)
    tokenizer = main.load_tokenizer(args.model_id)
    num_gpus, device_map = (None, None) if options.cpu else main.get_device_config()
    student = main.load_student_model(args, device_map, torch.bfloat16)
    teacher = main.load_teacher_model(args, num_gpus, torch.bfloat16, config_path=teacher_config)
    require(student.config._attn_implementation == teacher.module.config._attn_implementation == "sdpa",
            "Teacher and student must select SDPA")
    trainer_args = build_trainer_args(main, args, options)
    trainer = main.setup_trainer(student, teacher, tokenizer, dataset, trainer_args, args)

    settings = dict(
        steps=options.steps, layer=options.layer, cpu=options.cpu, warmup_ratio=WARMUP_RATIO,
        model_config_sha256=sha256(config_bytes), dataset_length=len(dataset),
        student_ds_config_sha256=sha256(student_config.read_bytes()),
        teacher_ds_config_sha256=sha256(teacher_config.read_bytes()),
        torch=torch.__version__, deepspeed=deepspeed.__version__, accelerate=accelerate.__version__,
        datasets=datasets.__version__, seed=args.seed, num_train_epochs=args.num_train_epochs, learning_rate=args.lr,
    )
    if not options.cpu:
        settings["model_weights_sha256"] = weights_digest[0]
    student_attention = student.model.layers[options.layer].self_attn
    teacher_attention = teacher.module.model.layers[options.layer].self_attn
    with ExitStack() as patches:
        trace = Trace(trainer, patches, settings)

        class Capture(transformers.TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                trace.watch_engine(state, teacher, student_attention)
                trace.watch_attention(teacher_attention, "teacher")
                trace.watch_attention(student_attention, "student")
                patches.enter_context(patch.object(trainer, "compute_loss", trace.observe_loss(trainer.compute_loss)))

            def on_step_end(self, args, state, control, **kwargs):
                trace.validate_step(state.global_step)
                if state.global_step == options.steps:
                    control.should_training_stop = True

        trainer.add_callback(Capture())
        result = trainer.train()

    require(result.global_step == options.steps, f"Expected {options.steps} steps, got {result.global_step}")
    payload = dict(schema=1, rank=rank, world_size=world, transformers=transformers.__version__,
                   settings=settings, measurements=list(trace.measurements()))
    if not options.cpu:
        payload["runtime"] = dict(
            cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(), gpu=torch.cuda.get_device_name(),
            compute_capability=torch.cuda.get_device_capability(),
        )
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    target = options.output_dir / f"rank-{rank}.json"
    temp = target.with_suffix(".json.tmp")
    temp.write_text(encoded, encoding="utf-8")
    dist.barrier()
    temp.replace(target)


if __name__ == "__main__":
    options = parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if options.cpu:
        os.environ.update(DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES="")
    import torch

    run(options)
