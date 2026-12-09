import importlib
import os
import gc
import json
import pickle
import re
from collections import ChainMap, defaultdict
from functools import partial
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open
from torch.overrides import TorchFunctionMode
# Import the modeling runtime before constructing a skeleton under torch.device("meta").
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel

from quantization.modules import LittleBitLinear

__all__ = ['patch_inst', 'load_quantized_model', 'apply_littlebit_patch', 'get_quant_func_and_mod']


def _match_pattern(patterns: list, model: nn.Module, name: str, mod: nn.Module) -> bool:
    """Match a module against a list of patterns (str, type, or regex)."""
    for _pattern in patterns:
        if isinstance(_pattern, str):
            if _pattern in name:
                return True
        elif isinstance(_pattern, type):
            if isinstance(mod, _pattern):
                return True
        elif isinstance(_pattern, re.Pattern):
            if _pattern.search(name):
                return True
    return False


def patch_inst(
    model: nn.Module,
    mapping: Optional[Dict[type, type]] = None,
    convert_kwargs: Optional[List[Tuple[list, dict]]] = None,
    exclude_names: Optional[List[str]] = None,
    device_map: dict = None,
):
    """
    Recursively patch instances of a model with quantized modules.
    """
    if mapping is None:
        from quantization.modules import LittleBitLinear
        mapping = {nn.Linear: LittleBitLinear}

    convert_kwargs = convert_kwargs or []
    exclude_names = exclude_names or []
    device_map = device_map or {}

    mapping_chained = ChainMap({}, mapping)
    default_device = device_map.get("", "cpu") if device_map else "cpu"

    for name, mod in model.named_modules():
        if any(ex in name for ex in exclude_names):
            continue

        current_kwargs = {}
        for pattern, d in convert_kwargs:
            if _match_pattern(pattern, model, name, mod):
                current_kwargs.update(d)

        if type(mod) in mapping_chained:
            mod.__class__ = mapping_chained[type(mod)]

            if hasattr(mod, '__quant_convert__'):
                original_device = next(mod.parameters(), torch.device("cpu")).device if list(
                    mod.parameters()) else default_device

                if device_map and original_device != default_device:
                    mod.to(default_device)

                mod.__quant_convert__(**current_kwargs)

                if device_map and original_device != default_device:
                    mod.to(original_device)


def load_module_and_get_attr(package_path, module_name):
    """
    Load a module from a package and get a specific attribute.
    """
    try:
        package = importlib.import_module(package_path)
        module = getattr(package, module_name)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"Could not load {module_name} from {package_path}: {e}")
    return module


def get_quant_func_and_mod(quant_func_name, quant_mod_name):
    """
    Get a quant function and a quant module.
    """
    for name in (quant_func_name, quant_mod_name):
        if not isinstance(name, str):
            raise ValueError("All names must be strings.")

    quant_func_package = "quantization.functions"
    quant_mod_package = "quantization.modules"

    quant_func = load_module_and_get_attr(quant_func_package, quant_func_name)
    quant_mod = load_module_and_get_attr(quant_mod_package, quant_mod_name)

    return quant_func, quant_mod


def apply_littlebit_patch(model: nn.Module, args, do_train: bool = False):
    """
    A high-level wrapper to apply LittleBit quantization patch to any model.
    This unifies the logic used in main.py (training) and eval.py (inference).
    
    Args:
        model: The model to patch (e.g., from AutoModel.from_config).
        args: Namespace containing quantization arguments (quant_func, split_dim, etc.).
        do_train: Whether to initialize for training (SVD decomp) or inference (empty/loading).
    """
    quant_func_name = getattr(args, "quant_func", "STEBinary")
    quant_mod_name = getattr(args, "quant_mod", "LittleBitLinear")
    quant_func, quant_mod = get_quant_func_and_mod(quant_func_name, quant_mod_name)

    mapping = {nn.Linear: quant_mod}

    common_kwargs = {
        "do_train": do_train,
        "quant_func": quant_func,
        "residual": getattr(args, "residual", False),
        "split_dim": getattr(args, "split_dim", 1024),
        "eff_bit": getattr(args, "eff_bit", 1.0),
        "min_split_dim": getattr(args, "min_split_dim", 8),
        "use_itq": getattr(args, "use_itq", False),
        "itq_n_iter": getattr(args, "itq_n_iter", 50),
    }

    KV_PATTERN = [re.compile(r'\.k_proj$'), re.compile(r'\.v_proj$')]
    kv_kwargs = {
        "ratio_factor": getattr(args, "kv_factor", 1.0),
    }

    convert_kwargs = [
        ([nn.Linear], common_kwargs),
        (KV_PATTERN, kv_kwargs),
    ]

    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", "").lower() if config else ""
    model_id_str = getattr(args, "model_id", "").lower()

    if "phi" in model_type or "phi" in model_id_str:
        try:
            from transformers.models.phi3.modeling_phi3 import Phi3Attention
            from quantization.modules.attention import PhiQKVSplitAttention

            mapping.update({Phi3Attention: PhiQKVSplitAttention})
            convert_kwargs.append(([Phi3Attention], {'config': config}))
        except ImportError:
            pass

    patch_inst(
        model,
        mapping=mapping,
        convert_kwargs=convert_kwargs,
        exclude_names=["lm_head"],
    )

    return model


# ===== Section 3: Model Loading & State Dict Processing =====
def _unsafe_bin_error(bin_path: str, err: Exception) -> RuntimeError:
    return RuntimeError(
        f"Could not load {bin_path} with torch.load(weights_only=True): {err}. The file holds objects other than "
        "tensors, and loading it fully would run code from the file. If you trust its source, load it yourself "
        "with torch.load(..., weights_only=False) and save the tensors as model.safetensors in the same "
        "directory (with safetensors.torch.save_file, cloning any tied weights if needed).")


def _load_and_process_state_dict(model_path: str, torch_dtype: torch.dtype):
    """
    Loads state_dict, handling safetensors (single or sharded) and unpacking binary weights.
    Returns (state_dict, was_packed_boolean).
    """
    state_dict = {}

    # 1. Load raw tensors
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    single_path = os.path.join(model_path, "model.safetensors")

    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        # Load unique shard files
        shard_files = set(index["weight_map"].values())
        for shard_file in shard_files:
            with safe_open(os.path.join(model_path, shard_file), framework="pt", device="cpu") as f:
                for key in f.keys():
                    state_dict[key] = f.get_tensor(key)
    elif os.path.exists(single_path):
        with safe_open(single_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
    else:
        # Fallback to pytorch bin if needed, or raise error
        bin_path = os.path.join(model_path, "pytorch_model.bin")
        if os.path.exists(bin_path):
            import inspect
            sig = inspect.signature(torch.load)
            kwargs = {"map_location": "cpu", "weights_only": True}
            if "mmap" in sig.parameters: kwargs["mmap"] = True

            # Never fall back to weights_only=False: unpickling arbitrary objects runs code from the file,
            # and the file may come from a downloaded Hub repository (issue #42). Only retry without mmap
            # when PyTorch rejects mmap on a legacy non-zip checkpoint.
            try:
                state_dict = torch.load(bin_path, **kwargs)
            except pickle.UnpicklingError as err:
                raise _unsafe_bin_error(bin_path, err) from err
            except RuntimeError as first_err:
                if "weights_only=True" in str(first_err):
                    raise _unsafe_bin_error(bin_path, first_err) from first_err
                if not (kwargs.pop("mmap", False) and "mmap" in str(first_err)):
                    raise
                try:
                    state_dict = torch.load(bin_path, **kwargs)
                except pickle.UnpicklingError as err:
                    raise _unsafe_bin_error(bin_path, err) from err
        else:
            raise FileNotFoundError(f"No model weights found in {model_path}")

    # 2. Check for packed weights
    has_packed_weights = any(key.endswith("_packed") for key in state_dict.keys())

    if not has_packed_weights:
        print("INFO: Legacy/Unpacked format detected.")
        return state_dict, False

    print("INFO: Packed format detected. Unpacking...")
    packed_components = defaultdict(dict)
    final_state_dict = {}

    # Regex to group: (layer.path).(param)_(packed|shape)
    # Example: model.layers.0.self_attn.q_proj.U_packed -> prefix=...q_proj, param=U, suffix=packed
    pattern = re.compile(r"^(.*)\.([^.]+?)_(packed|shape)$")

    for key, value in state_dict.items():
        match = pattern.match(key)
        if match:
            prefix, param_name, suffix_type = match.groups()
            packed_components[prefix][f"{param_name}_{suffix_type}"] = value
        else:
            final_state_dict[key] = value

    # Unpack
    for prefix, components in packed_components.items():
        # Identify parameter names (e.g., U, V, U_R)
        param_names = {k.rsplit('_', 1)[0] for k in components.keys() if k.endswith("_packed")}

        for name in param_names:
            packed_tensor = components.get(f"{name}_packed")
            shape_tensor = components.get(f"{name}_shape")

            if packed_tensor is not None and shape_tensor is not None:
                shape = tuple(shape_tensor.tolist())
                # Unpacking typically runs faster on CUDA if available, but staying on CPU to avoid OOM
                # If speed is issue, move packed_tensor to cuda, unpack, move back.
                from quantization.utils.binary_packer import binary_unpacker
                unpacked = binary_unpacker(packed_tensor, shape).to(torch_dtype)
                final_state_dict[f"{prefix}.{name}"] = unpacked
            else:
                # Should not happen if save was correct
                pass

    return final_state_dict, True


def _loaded_parameters(model: nn.Module, missing) -> set:
    """Keep the actual checkpoint-backed parameters alive across tie_weights()."""
    missing_set = set(missing)
    return {p for n, p in model.named_parameters(remove_duplicate=False) if n not in missing_set}


class _EmbeddingClones(TorchFunctionMode):
    """Keep direct clones alive so the final head can be checked after all tie hooks."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.clones = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func in (torch.clone, torch.Tensor.clone):
            source = args[0] if args else kwargs.get("input")
            if isinstance(source, torch.Tensor) and source.dtype == self.source.dtype and source.is_set_to(self.source):
                self.clones.append(result)
        return result


def _tie_weights(model, missing, loaded):
    if not (missing and getattr(model.config, "torchscript", False)
            and getattr(model.config.get_text_config(decoder=True), "tie_word_embeddings", True)):
        model.tie_weights()
        return

    output = model.get_output_embeddings()
    previous = getattr(output, "weight", None)
    source = model.get_input_embeddings().weight if previous is not None else None
    if source not in loaded or previous in loaded:
        model.tie_weights()
        return

    with _EmbeddingClones(source) as tracked:
        model.tie_weights()
    head = model.get_output_embeddings().weight
    if (any(head.is_set_to(clone) for clone in tracked.clones)
            and head.dtype == source.dtype
            and torch.equal(head.contiguous().view(torch.uint8), source.contiguous().view(torch.uint8))):
        loaded.add(head)


def _check_missing_keys(model: nn.Module, missing, loaded: set, strict: bool):
    """Fail on parameters the checkpoint did not provide.

    A missing parameter keeps the zeros it was initialized with, so loading would otherwise succeed
    with a silently broken layer. A missing key that tie_weights() pointed at a tensor read from the
    checkpoint or a verified clone of it (lm_head.weight with tied embeddings) is fine. Tying can
    also replace a loaded head with a missing, zero embedding, and that must still be reported.
    Missing buffers only warn, since older checkpoints may predate a buffer.
    """
    if not missing:
        return
    params = dict(model.named_parameters(remove_duplicate=False))
    missing_params = [k for k in missing if k in params and params[k] not in loaded]
    missing_buffers = [k for k in missing if k not in params]
    if missing_buffers:
        print(f"WARNING: Missing buffers ({len(missing_buffers)}): {missing_buffers}")
    if not missing_params:
        return
    msg = (f"{len(missing_params)} parameter(s) are missing from the checkpoint and would stay zero: "
           f"{missing_params}")
    if strict:
        raise RuntimeError(msg + ". Check that the checkpoint is complete and that the quantization config "
                           "matches it, or pass strict=False to load anyway.")
    print(f"WARNING: {msg}")


def load_quantized_model(model_path: str,
                         quant_args,
                         torch_dtype,
                         device: str = "auto",
                         fold: bool = True,
                         strict: bool = True,
                         trust_remote_code: bool = False) -> PreTrainedModel:
    """
    Loads a pre-quantized model from a directory.
    Replaces `modeling.py` usage with dynamic `AutoModel` patching.
    
    Args:
        model_path: Path to the quantized model directory
        quant_args: Namespace containing quantization parameters (quant_func, eff_bit, etc.)
        torch_dtype: Data type for model parameters
        device: Target device (default: "auto")
        fold: Merge scales into the binary factors for faster inference (default: True)
        strict: Raise if a parameter is not in the checkpoint instead of leaving it zero (default: True)
        trust_remote_code: Allow custom model code referenced by config.json (default: False). Leave it off
            unless the architecture needs it and you trust the checkpoint's source.
    """
    if not os.path.isdir(model_path):
        raise ValueError(f"Model path must be a directory: {model_path}")

    print(f"INFO: Loading configuration from '{model_path}'...")
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)

    # Automatically add quantization parameters to config
    quant_params = {
        "quant_func": getattr(quant_args, "quant_func", "STEBinary"),
        "quant_mod": getattr(quant_args, "quant_mod", "LittleBitLinear"),
        "eff_bit": getattr(quant_args, "eff_bit", 1.0),
        "split_dim": getattr(quant_args, "split_dim", 1024),
        "residual": getattr(quant_args, "residual", False),
        "is_po2": getattr(quant_args, "is_po2", False),
        "num_expert": getattr(quant_args, "num_expert", 4),
        "kv_factor": getattr(quant_args, "kv_factor", 1.0),
        "min_split_dim": getattr(quant_args, "min_split_dim", 8),
        "use_itq": getattr(quant_args, "use_itq", False),
        "itq_n_iter": getattr(quant_args, "itq_n_iter", 50),
    }
    for key, value in quant_params.items():
        if hasattr(quant_args, key) or not hasattr(config, key):
            setattr(config, key, value)

    # 1. Create Skeleton Model on Meta Device
    print(f"INFO: Initializing structure for {config.model_type} on meta...")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)

    model.to_empty(device="cpu")

    print("INFO: Cleaning uninitialized memory and fixing buffers...")
    for param in model.parameters():
        param.data.zero_()

    for name, module in model.named_modules():
        if "rotary_emb" in name.lower() or "rope" in name.lower():
            if hasattr(module, 'inv_freq'):
                module.__init__(config=config) if 'config' in module.__init__.__code__.co_varnames else module.__init__(
                    module.dim, module.max_position_embeddings, module.base)

    # 2. Patch Model Structure
    if not hasattr(quant_args, "model_id") or not quant_args.model_id:
        quant_args.model_id = model_path

    print("INFO: Applying quantization patch...")
    model = apply_littlebit_patch(model, quant_args, do_train=False)

    # 3. Load Weights
    print("INFO: Loading state dictionary...")
    state_dict, was_unpacked = _load_and_process_state_dict(model_path, torch_dtype)

    # Load into model
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    loaded = _loaded_parameters(model, missing)
    if unexpected:
        print(f"WARNING: Unexpected keys ({len(unexpected)}): {unexpected}")

    print("INFO: Tying model weights...")
    try:
        _tie_weights(model, missing, loaded)
    except Exception as e:
        print(f"WARN: tie_weights() failed: {e}")

    if hasattr(model, "lm_head") and getattr(getattr(model.lm_head, "weight", None), "is_meta", False):
        print("WARN: lm_head.weight is still on meta. Manually resolving...")
        if hasattr(model, "get_input_embeddings"):
            emb = model.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight") and not getattr(emb.weight, "is_meta", False):
                model.lm_head.weight = emb.weight
        else:
            w = model.lm_head.weight
            model.lm_head.weight = nn.Parameter(torch.empty(w.shape, device="cpu", dtype=torch_dtype))
            model.lm_head.weight.data.zero_()

    _check_missing_keys(model, missing, loaded, strict)

    del state_dict, loaded
    gc.collect()

    # 4. Post-Process (Binarization Flag & casting)
    for param in model.parameters():
        if param.device.type != 'meta' and param.is_floating_point() and param.dtype != torch_dtype:
            param.data = param.data.to(torch_dtype)

    if was_unpacked:
        print("INFO: Setting modules to binarized inference mode.")
        for module in model.modules():
            if isinstance(module, LittleBitLinear):
                module._binarized = True
    else:
        print(f"INFO: Legacy format. Binarizing latent factors ({torch_dtype})...")
        # Binarize latent factors once so forward() doesn't re-sign them every call
        for module in model.modules():
            if isinstance(module, LittleBitLinear):
                for name in ("U", "V", "U_R", "V_R"):
                    param = getattr(module, name, None)
                    if param is not None and param.device.type != 'meta':
                        param.data = module.quant_func(param.data)
                module._binarized = True

    # Ensure head is correct dtype
    if hasattr(model, 'lm_head') and model.lm_head is not None:
        model.lm_head.to(torch_dtype)

    print("INFO: Checking for remaining meta tensors...")
    for name, module in model.named_modules():
        # Handle Parameters
        for param_name, param in list(module.named_parameters(recurse=False)):
            if param.device.type == 'meta':
                full_name = f"{name}.{param_name}" if name else param_name
                if strict:
                    raise RuntimeError(f"Parameter '{full_name}' was never loaded (still on meta). "
                                       f"Pass strict=False to zero-fill it instead.")
                print(f"WARNING: Materializing meta parameter '{full_name}' with zeros.")
                # Create new parameter on CPU and replace
                new_param = nn.Parameter(torch.zeros_like(param, device="cpu", dtype=torch_dtype),
                                         requires_grad=param.requires_grad)
                setattr(module, param_name, new_param)

    if fold:
        for module in model.modules():
            if isinstance(module, LittleBitLinear):
                module.fold_for_inference()

    # 5. Move to device
    if device == "auto":
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)

    print(f"INFO: Moving model to {target_device}...")
    model.to(target_device)

    print(f"Model ready on {target_device}")
    return model
