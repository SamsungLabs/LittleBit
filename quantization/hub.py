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
import re
import json
import gc
import torch
import tempfile
import shutil
import argparse
import torch.nn as nn
from pathlib import Path, PurePosixPath
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    PyTorchModelHubMixin,
    snapshot_download,
    create_repo,
)
from huggingface_hub.utils import filter_repo_objects
from transformers import AutoConfig, AutoModelForCausalLM

from .utils.quant_util import load_quantized_model, apply_littlebit_patch
from .modules import LittleBitLinear


# Keyword arguments from_pretrained forwards to snapshot_download.
_HUB_DOWNLOAD_KWARGS = {"cache_dir", "token"}

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
                   "tokenizer.model", "added_tokens.json", "chat_template.jinja"]

_WEIGHT_FILE = re.compile(r"model(?:-[0-9]{5}-of-[0-9]{5})?\.safetensors|model\.safetensors\.index\.json")


def _obsolete_files(previous, generated, selected):
    missing = previous - generated
    weights = {name for name in generated if _WEIGHT_FILE.fullmatch(name)}
    obsolete = set()
    selected_weights = weights & selected
    if selected_weights:
        if selected_weights != weights:
            raise ValueError(
                f"Upload filters selected a partial checkpoint ({len(selected_weights)} of {len(weights)} weight files). "
                "Adjust allow_patterns or ignore_patterns to include the index and every shard, "
                "or exclude both *.safetensors and *.safetensors.index.json for a metadata-only upload."
            )
        obsolete.update(name for name in missing if _WEIGHT_FILE.fullmatch(name))
    if "tokenizer_config.json" in selected and "chat_template.jinja" in missing:
        obsolete.add("chat_template.jinja")
    return obsolete


def _install_checkpoint(stage, destination, files):
    for name in sorted(files, key=lambda name: name == "model.safetensors.index.json"):
        target = destination / name
        if target.parent.resolve() != target.parent:
            raise ValueError(f"Cannot save through a linked directory: {target.parent}")
        target.parent.mkdir(parents=True, exist_ok=True)
        (stage / name).replace(target)
    previous = {path.name for path in destination.iterdir() if path.is_file()}
    for name in _obsolete_files(previous, files, files):
        (destination / name).unlink()


class _CheckpointUploader(HfApi):
    """Upload a staged checkpoint and its deletions in a single commit."""

    def __init__(self, token, generated, path_in_repo, delete_patterns):
        super().__init__(token=token)
        self.generated = generated
        self.folder = PurePosixPath((path_in_repo or "").strip("/"))
        self.delete_patterns = delete_patterns

    def upload_checkpoint(
        self,
        repo_id,
        folder_path,
        *,
        allow_patterns=None,
        ignore_patterns=None,
        commit_message=None,
        revision=None,
        **kwargs,
    ):
        folder_path = Path(folder_path)
        selected = filter_repo_objects(
            sorted(self.generated),
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        )
        operations = [
            CommitOperationAdd(
                path_in_repo=(self.folder / name).as_posix(),
                path_or_fileobj=str(folder_path / name),
            )
            for name in selected
        ]
        return self.create_commit(
            repo_id=repo_id,
            operations=operations,
            repo_type="model",
            revision=revision,
            commit_message=commit_message or "Upload LittleBit checkpoint",
            **kwargs,
        )

    def create_commit(self, repo_id, operations, *, revision=None, parent_commit=None, **kwargs):
        # Compute obsolete-file and delete_patterns deletions against the actual parent revision.
        info = self.model_info(repo_id, revision=parent_commit or revision, expand=["sha", "siblings"])
        if info.siblings is None:
            names = self.list_repo_files(repo_id, revision=info.sha)
        else:
            names = (entry.rfilename for entry in info.siblings)
        remote = {}
        for name in names:
            path = PurePosixPath(name)
            if self.folder in path.parents:
                remote[path.relative_to(self.folder).as_posix()] = name

        operations = list(operations)
        selected = {PurePosixPath(op.path_in_repo).relative_to(self.folder).as_posix() for op in operations}
        deletions = _obsolete_files(remote.keys(), self.generated, selected)
        if self.delete_patterns:
            deletions.update(filter_repo_objects(remote, allow_patterns=self.delete_patterns))
        for name in sorted(deletions - selected):
            if remote[name] != ".gitattributes":
                operations.append(CommitOperationDelete(remote[name], is_folder=False))
        return super().create_commit(repo_id=repo_id, operations=operations, revision=revision,
                                     parent_commit=parent_commit or info.sha, **kwargs)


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
    quant_mod: str = "LittleBitLinear"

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
        self._source_dir = Path(source_dir).expanduser().resolve() if source_dir else None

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
        save_directory = Path(save_directory).resolve()
        save_directory.mkdir(parents=True, exist_ok=True)
        # Transformers cleans shard-like filenames when saving into a populated directory.
        with tempfile.TemporaryDirectory(dir=save_directory) as tmp:
            stage = Path(tmp)
            files = self._write_checkpoint(stage)
            _install_checkpoint(stage, save_directory, files)

    def _write_checkpoint(self, save_directory):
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
            sources = [self._source_dir / name for name in TOKENIZER_FILES]
            for directory in ("chat_templates", "additional_chat_templates"):
                sources.extend((self._source_dir / directory).glob("*.jinja"))
            for src in sources:
                if src.is_file():
                    target = save_directory / src.relative_to(self._source_dir)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, target)
        return {p.relative_to(save_directory).as_posix() for p in save_directory.rglob("*") if p.is_file()}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "auto",
        fold: bool = True,
        strict: bool = True,
        trust_remote_code: bool = False,
        **kwargs,
    ) -> "LittleBitModel":
        """
        Load model from local path or HuggingFace Hub.

        kwargs may be LittleBitConfig fields (they override the saved config) or Hub download
        arguments (cache_dir, token). Anything else raises TypeError instead of being ignored.
        With strict=True (default), a checkpoint that lacks a parameter raises instead of loading as zeros.
        trust_remote_code=False (default) refuses custom model code referenced by the checkpoint's config.json;
        the supported architectures are built into transformers and do not need it.
        """
        # 1. Separate quantization-related parameters from kwargs
        # (to prevent conflicts with HuggingFace Hub download logic)
        littlebit_kwargs = {k: v for k, v in kwargs.items() if k in LittleBitConfig.__dataclass_fields__}
        for k in list(littlebit_kwargs.keys()):
            kwargs.pop(k)
        unknown = sorted(set(kwargs) - _HUB_DOWNLOAD_KWARGS)
        if unknown:
            raise TypeError(f"from_pretrained() got unexpected keyword argument(s) {unknown}. "
                            f"Expected LittleBitConfig fields {sorted(LittleBitConfig.__dataclass_fields__)} "
                            f"or Hub arguments {sorted(_HUB_DOWNLOAD_KWARGS)}.")

        # Download from Hub if this looks like a Hub model ID
        local_path = os.path.expanduser(pretrained_model_name_or_path)
        if not os.path.isdir(local_path):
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
        config_dict = {}
        if quant_config_path.exists():
            with open(quant_config_path) as f:
                config_dict = json.load(f)
        config = LittleBitConfig.from_dict(config_dict)

        # 3. Attempt to load from config.json (Fallback for older models)
        model_config_path = Path(local_path) / "config.json"
        if model_config_path.exists():
            with open(model_config_path) as f:
                model_config = json.load(f)
            for key in LittleBitConfig.__dataclass_fields__:
                if key in model_config and key not in config_dict:
                    setattr(config, key, model_config[key])
            if "num_expert" in model_config:
                config.num_expert = model_config["num_expert"]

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
            strict=strict,
            trust_remote_code=trust_remote_code,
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

        Uploads the generated files in one commit. Uploading a complete set of weights also
        removes obsolete LittleBit weight files at the destination. Upload filters must select
        all generated weight files or none. Explicit delete_patterns still apply to metadata-only uploads.

        Args:
            repo_id: Repository ID (e.g., "username/my-littlebit-model")
            use_temp_dir: Kept for compatibility. A temporary directory is used unless local_dir is given.
            commit_message: Git commit message for the push
            private: Create repository as private
            token: HuggingFace API token (uses cached token if None)
            local_dir: Optional directory to keep a copy of the files prepared for upload
            **kwargs: HfApi.upload_folder options, including revision (or branch), create_pr,
                path_in_repo, allow_patterns, ignore_patterns and delete_patterns. run_as_future=True
                returns a Future and retains the serialized checkpoint until the upload finishes.

        Returns:
            The SDK's CommitInfo, or a Future resolving to it with run_as_future=True.

        Example:
            >>> model.push_to_hub("my-littlebit-7b-0.1bpw", private=True)
        """
        branch = kwargs.pop("branch", None)
        revision = kwargs.pop("revision", None)
        if branch is not None and revision is not None and branch != revision:
            raise ValueError("branch and revision must identify the same revision")
        run_as_future = kwargs.pop("run_as_future", False)
        # ModelHubMixin.save_pretrained(push_to_hub=True) supplies both options.
        kwargs.pop("model_card_kwargs", None)
        kwargs.pop("config", None)
        repo_id = create_repo(repo_id, exist_ok=True, private=private, token=token).repo_id
        destination = Path(local_dir).resolve() if local_dir else None
        if destination is not None:
            destination.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory()
        try:
            stage = Path(tmp.name)
            files = self._write_checkpoint(stage)
            (stage / "README.md").write_text(self._generate_readme(repo_id), encoding="utf-8")
            files.add("README.md")
            if destination is not None:
                # Keep an independent upload snapshot if the caller reuses or edits local_dir.
                with tempfile.TemporaryDirectory(dir=destination) as local_stage:
                    shutil.copytree(stage, local_stage, dirs_exist_ok=True)
                    _install_checkpoint(Path(local_stage), destination, files)
            path_in_repo = kwargs.pop("path_in_repo", None)
            delete_patterns = kwargs.pop("delete_patterns", None)
            allow_patterns = kwargs.pop("allow_patterns", None)
            ignore_patterns = kwargs.pop("ignore_patterns", None)
            api = _CheckpointUploader(token, files, path_in_repo, delete_patterns)

            def upload():
                with tmp:
                    return api.upload_checkpoint(
                        repo_id=repo_id,
                        folder_path=stage,
                        allow_patterns=allow_patterns,
                        ignore_patterns=ignore_patterns,
                        revision=revision or branch,
                        commit_message=commit_message,
                        **kwargs,
                    )

            if run_as_future:
                future = api.run_as_future(upload)
                future.add_done_callback(lambda done: tmp.cleanup() if done.cancelled() else None)
                return future
            return upload()
        except BaseException:
            tmp.cleanup()
            raise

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
