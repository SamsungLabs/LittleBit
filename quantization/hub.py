"""
Hugging Face Hub integration for LittleBit models.

Provides PyTorchModelHubMixin-based classes for native `from_pretrained()` and `push_to_hub()` support.

Usage:
    # Direct usage
    from quantization.hub import LittleBitModel
    model = LittleBitModel.from_pretrained("username/littlebit-llama-7b-0.1bpw")
    model.push_to_hub("username/my-littlebit-model")
"""

import os
import json
import gc
import torch
import tempfile
import shutil
import argparse
import torch.nn as nn
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict
from huggingface_hub import HfApi, PyTorchModelHubMixin, snapshot_download, create_repo
from transformers import AutoConfig, AutoModelForCausalLM

from .utils.quant_util import load_quantized_model, apply_littlebit_patch
from .modules import LittleBitLinear


TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
                   "tokenizer.model"]


@dataclass
class LittleBitConfig:
    """Quantization configuration for LittleBit models."""
    quant_func: str = "STEBinary"
    eff_bit: float = 1.0
    split_dim: int = 1024
    residual: bool = False
    kv_factor: float = 1.0
    min_split_dim: int = 8
    use_itq: bool = False
    itq_n_iter: int = 50

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "LittleBitConfig":
        valid_keys = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


class LittleBitModel(nn.Module, PyTorchModelHubMixin):
    """
    LittleBit model wrapper with native HuggingFace Hub support.
    
    This class wraps a quantized model and provides native `from_pretrained()` and 
    `push_to_hub()` methods. Saved models are loaded with `LittleBitModel.from_pretrained()`; the
    quantized layers are not registered with `transformers.AutoModelForCausalLM`.

    Usage:
        >>> from quantization.hub import LittleBitModel
        >>> 
        >>> # Load from Hub
        >>> model = LittleBitModel.from_pretrained(
        ...     "username/littlebit-llama-7b-0.1bpw",
        ...     torch_dtype=torch.bfloat16
        ... )
        >>> 
        >>> # Push to Hub
        >>> model.push_to_hub("username/my-littlebit-model")
    """
    def __init__(
        self,
        model: torch.nn.Module,
        config: LittleBitConfig,
        base_model_id: Optional[str] = None,
        source_dir: Optional[str] = None,
    ):
        """
        Initialize the LittleBit wrapper.
        
        Args:
            model: The underlying quantized PyTorch model
            config: LittleBit quantization configuration
            base_model_id: Original model ID (e.g., "meta-llama/Llama-2-7b")
            source_dir: Directory the model was loaded from; tokenizer files are copied from it on save
        """
        super().__init__()
        self.model = model
        self._littlebit_config = config
        self._base_model_id = base_model_id
        self._source_dir = source_dir

    @property
    def config(self):
        """Return the underlying model's config."""
        return self.model.config

    @property
    def littlebit_config(self) -> LittleBitConfig:
        """Return the LittleBit quantization config."""
        return self._littlebit_config

    def _save_pretrained(self, save_directory: Path, **kwargs):
        """
        Save the model to a local directory.
        
        Saves:
            - littlebit_config.json: Quantization parameters
            - config.json, generation_config.json, model.safetensors: written by transformers'
              save_pretrained(), which also handles tied embeddings and sharding
            - tokenizer files from the directory the model was loaded from (if present)
        """
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        # Save LittleBit quantization config
        quant_config_path = save_directory / "littlebit_config.json"
        with open(quant_config_path, "w") as f:
            json.dump(self._littlebit_config.to_dict(), f, indent=2)

        # Save base model info
        if self._base_model_id:
            base_config_path = save_directory / "base_model.json"
            with open(base_config_path, "w") as f:
                json.dump({"model_id": self._base_model_id}, f, indent=2)

        # Keep the quantization params in config.json too (from_pretrained falls back to them), the same
        # way main.py saves. No auto_map: the quantized model cannot be built by AutoModelForCausalLM.
        for key, value in self._littlebit_config.to_dict().items():
            setattr(self.model.config, key, value)
        self.model.save_pretrained(save_directory, safe_serialization=True)

        # Copy tokenizer files from the directory the model came from
        if self._source_dir:
            for name in TOKENIZER_FILES:
                src = Path(self._source_dir) / name
                if src.is_file() and src.resolve() != (save_directory / name).resolve():
                    shutil.copy(src, save_directory / name)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "auto",
        fold: bool = True,
        **kwargs,
    ) -> "LittleBitModel":
        """
        Load model from local path or HuggingFace Hub.
        """
        # 1. Separate quantization-related parameters from kwargs
        # (to prevent conflicts with HuggingFace Hub download logic)
        littlebit_kwargs = {k: v for k, v in kwargs.items() if k in LittleBitConfig.__dataclass_fields__}
        for k in list(littlebit_kwargs.keys()):
            kwargs.pop(k)

        # Download from Hub if this looks like a Hub model ID
        local_path = pretrained_model_name_or_path
        if not os.path.isdir(pretrained_model_name_or_path):
            try:
                # Use snapshot_download to pull the entire repository securely into cache
                local_dir = snapshot_download(
                    repo_id=pretrained_model_name_or_path,
                    cache_dir=kwargs.get("cache_dir"),
                    token=kwargs.get("token"),
                )
                local_path = local_dir
            except Exception as e:
                raise ValueError(f"Failed to download model from HuggingFace Hub: {e}")

        # 2. First, attempt to load littlebit_config.json (for newer models)
        quant_config_path = Path(local_path) / "littlebit_config.json"
        if quant_config_path.exists():
            with open(quant_config_path) as f:
                config_dict = json.load(f)
            config = LittleBitConfig.from_dict(config_dict)
        else:
            config = LittleBitConfig()

        # 3. Attempt to load from config.json (Fallback for older models)
        model_config_path = Path(local_path) / "config.json"
        if model_config_path.exists():
            with open(model_config_path) as f:
                model_config = json.load(f)
            for key in [
                    "quant_func", "eff_bit", "split_dim", "residual", "quant_mod", "num_expert", "kv_factor", "use_itq",
                    "itq_n_iter"
            ]:
                # Apply fallback if the key exists in model_config and hasn't been explicitly set in config
                if key in model_config and (not hasattr(config, key)
                                            or getattr(config, key) == getattr(LittleBitConfig(), key)):
                    setattr(config, key, model_config[key])

        # 4. Final overwrite with kwargs provided directly by the user (highest priority)
        for k, v in littlebit_kwargs.items():
            setattr(config, k, v)

        # Create quant_args namespace
        quant_args = argparse.Namespace(
            quant_func=getattr(config, "quant_func", "STEBinary"),
            eff_bit=getattr(config, "eff_bit", 1.0),
            split_dim=getattr(config, "split_dim", 1024),
            residual=getattr(config, "residual", False),
            kv_factor=getattr(config, "kv_factor", 1.0),
            min_split_dim=getattr(config, "min_split_dim", 8),
            quant_mod=getattr(config, "quant_mod", "LittleBitLinear"),
            use_itq=getattr(config, "use_itq", False),
            itq_n_iter=getattr(config, "itq_n_iter", 50),
            model_id=local_path,
        )

        # Load model using existing infrastructure
        model = load_quantized_model(
            model_path=local_path,
            quant_args=quant_args,
            torch_dtype=torch_dtype,
            device=device,
            fold=fold,
        )

        # Load base model info (Optional)
        base_model_id = None
        base_config_path = Path(local_path) / "base_model.json"
        if base_config_path.exists():
            with open(base_config_path) as f:
                base_info = json.load(f)
            base_model_id = base_info.get("model_id")

        return cls(model, config, base_model_id=base_model_id, source_dir=local_path)

    def _generate_readme(self, repo_id: str) -> str:
        """Generate README.md content with model metadata."""
        model_name = repo_id.split("/")[-1]

        sections = [
            # YAML frontmatter
            "---\n"
            "license: other\n"
            "tags:\n"
            "- quantization\n"
            "- littlebit\n"
            f"- {self.config.model_type}\n"
            "---\n",

            # Title
            f"# {model_name}\n\n"
            "A LittleBit quantized model.\n",

            # Quantization config
            "## Quantization Config\n\n" + "\n".join([
                f"- **Quantization Function**: {self._littlebit_config.quant_func}",
                f"- **Effective Bits**: {self._littlebit_config.eff_bit}",
                f"- **Split Dim**: {self._littlebit_config.split_dim}",
                f"- **Residual**: {self._littlebit_config.residual}",
                f"- **KV Factor**: {self._littlebit_config.kv_factor}",
            ]) + "\n",

            # Usage
            "## Usage\n\n"
            "Load the model with `LittleBitModel` from the LittleBit repository:\n\n"
            f"```python\n"
            f"from quantization.hub import LittleBitModel\n\n"
            f"model = LittleBitModel.from_pretrained(\"{repo_id}\")\n"
            f"```\n",

            # Original model
            "## Original Model\n\n" +
            (f"Base model: [{self._base_model_id}](https://huggingface.co/{self._base_model_id})\n"
             if self._base_model_id else "- Not specified\n"),

            # Model details
            "## Model Details\n\n" + "\n".join([
                f"- **Model Type**: {self.config.model_type}",
                f"- **Hidden Size**: {getattr(self.config, 'hidden_size', 'N/A')}",
                f"- **Num Attention Heads**: {getattr(self.config, 'num_attention_heads', 'N/A')}",
                f"- **Num Hidden Layers**: {getattr(self.config, 'num_hidden_layers', 'N/A')}",
            ]),

            # Citation
            "## Citation\n\n"
            "If you use this model, please cite:\n\n"
            "```\n"
            "@inproceedings{littlebit2025,\n"
            "  title={LittleBit: Ultra Low-Bit Quantization via Latent Factorization},\n"
            "  author={Lee, Banseok and Kim, Dongkyu and You, Youngcheon and Kim, Youngmin},\n"
            "  booktitle={NeurIPS},\n"
            "  year={2025}\n"
            "}\n"
            "```",
        ]

        return "\n\n".join(sections)

    def push_to_hub(
        self,
        repo_id: str,
        use_temp_dir: bool = True,
        commit_message: str = "Push LittleBit quantized model to Hub",
        private: bool = False,
        token: Optional[str] = None,
        local_dir: Optional[str] = None,
        **kwargs,
    ) -> str:
        """
        Push the model to HuggingFace Hub.

        Saves the quantization config, model weights, tokenizer files and a README into one directory,
        then uploads that directory as is.

        Args:
            repo_id: Repository ID (e.g., "username/my-littlebit-model")
            use_temp_dir: Kept for compatibility. A temporary directory is used unless local_dir is given.
            commit_message: Git commit message for the push
            private: Create repository as private
            token: HuggingFace API token (uses cached token if None)
            local_dir: Optional directory to prepare the files in; it is kept after the push
            **kwargs: Passed to `HfApi.upload_folder` (e.g. revision, create_pr)

        Returns:
            URL of the commit on the Hub

        Example:
            >>> model.push_to_hub("my-littlebit-7b-0.1bpw", private=True)
        """
        create_repo(repo_id, exist_ok=True, private=private, token=token)

        # Prepare save directory
        if local_dir:
            save_dir = Path(local_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
        else:
            save_dir = Path(tempfile.mkdtemp())

        try:
            # Save all files
            self._save_pretrained(save_dir)

            # Add README with model metadata
            readme_content = self._generate_readme(repo_id)

            with open(save_dir / "README.md", "w") as f:
                f.write(readme_content)

            # Upload exactly this directory. PyTorchModelHubMixin.push_to_hub would save the model again
            # into its own temporary directory and upload that, without the README written above.
            return HfApi(token=token).upload_folder(
                repo_id=repo_id,
                repo_type="model",
                folder_path=str(save_dir),
                commit_message=commit_message,
                **kwargs,
            )

        finally:
            # Cleanup temp directory if we created it
            if not local_dir and save_dir.exists():
                shutil.rmtree(save_dir, ignore_errors=True)

    def to(self, *args, **kwargs):
        """Delegate to() call to underlying model."""
        self.model = self.model.to(*args, **kwargs)
        return self

    def cuda(self, **kwargs):
        """Delegate cuda() call to underlying model."""
        self.model = self.model.cuda(**kwargs)
        return self

    def cpu(self):
        """Delegate cpu() call to underlying model."""
        self.model = self.model.cpu()
        return self

    def state_dict(self, *args, **kwargs):
        """Get state dict from underlying model."""
        return self.model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load state dict into underlying model."""
        return self.model.load_state_dict(state_dict, strict=strict, assign=assign)

    def parameters(self, recurse=True):
        """Iterate over model parameters."""
        return self.model.parameters()

    def named_parameters(self, recurse=True):
        """Iterate over named model parameters."""
        return self.model.named_parameters(recurse)

    def modules(self):
        """Iterate over submodules."""
        return self.model.modules()

    def children(self):
        """Iterate over child modules."""
        return self.model.children()

    def __getattr__(self, name: str):
        """Delegate attribute access to underlying model.
        
        This allows the wrapper to be used transparently with
        model methods like .generate(), .forward(), etc.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

    def forward(self, *args, **kwargs):
        """Delegate forward pass to underlying model."""
        return self.model.forward(*args, **kwargs)

    def generate(self, *args, **kwargs):
        """Delegate generate() to underlying model."""
        return self.model.generate(*args, **kwargs)
