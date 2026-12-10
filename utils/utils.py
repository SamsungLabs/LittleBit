def from_pretrained_compat_kwargs(torch_dtype):
    from transformers import PreTrainedConfig, PreTrainedModel

    use_dtype = (
        hasattr(PreTrainedConfig, "dtype")
        or isinstance(getattr(PreTrainedConfig, "torch_dtype", None), property)
    )
    kwargs = {"dtype": torch_dtype} if use_dtype else {"torch_dtype": torch_dtype}
    if hasattr(PreTrainedModel, "set_use_kernels"):
        kwargs["use_kernels"] = False
    return kwargs


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


def prepare_model_for_training(model, exclude=("lm_head", "embed")):
    for name, param in model.named_parameters():
        if any(key in name for key in exclude):
            param.requires_grad = False

    # For backward compatibility
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:

        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)

        model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    # enable gradient checkpointing for memory efficiency
    (getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable)()
    return model
