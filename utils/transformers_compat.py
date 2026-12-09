import inspect

from transformers import PreTrainedModel, TrainingArguments


def supports_hub_kernels(model_cls=PreTrainedModel) -> bool:
    return hasattr(model_cls, "set_use_kernels")


def from_pretrained_kwargs(
    torch_dtype,
    *,
    trust_remote_code: bool = False,
    disable_hub_kernels: bool = True,
    model_cls=PreTrainedModel,
) -> dict:
    kwargs = {"trust_remote_code": trust_remote_code}
    if supports_hub_kernels(model_cls):
        kwargs["dtype"] = torch_dtype
        if disable_hub_kernels:
            kwargs["use_kernels"] = False
    else:
        kwargs["torch_dtype"] = torch_dtype
    return kwargs


def warmup_training_kwargs(warmup_ratio, training_args_cls=TrainingArguments) -> dict:
    params = inspect.signature(training_args_cls).parameters
    if "warmup_ratio" not in params or params["warmup_ratio"].default is None:
        return {"warmup_steps": warmup_ratio}
    return {"warmup_ratio": warmup_ratio}


def enable_activation_checkpointing(model) -> None:
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable()
    else:
        model.gradient_checkpointing_enable()
