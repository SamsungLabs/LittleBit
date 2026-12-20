<div align="center">

# The LittleBit Project

**Sub-1-Bit LLM Compression via Latent Factorization**

Official implementation of **LittleBit** from NeurIPS 2025 and **LittleBit-2** from ICML 2026.

</div>

---

## Papers

**LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment**, ICML 2026<br>
Banseok Lee, Youngmin Kim<br>
[![arXiv](https://img.shields.io/badge/arXiv-2603.00042-b31b1b.svg)](https://arxiv.org/abs/2603.00042)
[![ICML](https://img.shields.io/badge/ICML-2026-blue.svg)](https://icml.cc/)

**LittleBit: Ultra Low-Bit Quantization via Latent Factorization**, NeurIPS 2025<br>
Banseok Lee\*, Dongkyu Kim\*, Youngcheon You, Youngmin Kim<br>
\*Equal contribution.<br>
[![arXiv](https://img.shields.io/badge/arXiv-2506.13771-b31b1b.svg)](https://arxiv.org/abs/2506.13771)
[![NeurIPS](https://img.shields.io/badge/NeurIPS-2025-blue.svg)](https://neurips.cc/)

---

## Overview

**LittleBit** compresses large language models down to 0.1 bits per weight. It factorizes each dense weight matrix into low-rank latent factors, binarizes those factors with `SmoothSign` during quantization-aware training, and restores magnitude through learned vector scales. Optional residual factorization decomposes the approximation error with a second binary factor pair.

**LittleBit-2** aligns the SVD-derived factors to the binary hypercube before training through joint iterative quantization. Pass `--use_itq True` to enable LittleBit-2 initialization with no change to the deployed layer or inference cost.

## Supported models

LittleBit supports these model families:

- OPT
- Llama, Llama 2, and Llama 3
- Phi-4
- Qwen2.5, QwQ, and Qwen3
- Gemma 2 and Gemma 3

---

## Install dependencies

Create a Python 3.12 environment. Install the CUDA toolkit, then install PyTorch before the remaining packages in `requirements.txt`.

```bash
conda create -n littlebit python=3.12
conda activate littlebit

# Install the CUDA toolkit for your PyTorch CUDA build. Adjust the CUDA version if needed.
conda install nvidia/label/cuda-12.8.1::cuda-toolkit -c nvidia/label/cuda-12.8.1

# Install CUDA PyTorch first, then install the remaining dependencies.
pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

> [!IMPORTANT]
> `requirements.txt` pins `transformers==4.51.*` to reproduce the paper results. `main.py`, Phi attention patching, and `LittleBitModel` also support `transformers` 5.x.

---

## Train a model

Run quantization-aware training with DeepSpeed. By default, `LittleBitLinear` uses LittleBit SVD initialization. On the first run, `main.py` tokenizes and caches the dataset under `--data_root`.

```bash
deepspeed --num_gpus=4 main.py \
	--model_id meta-llama/Llama-2-7b-hf \
	--dataset c4_wiki \
	--save_dir ./outputs \
	--f_name Llama-2-7b-LittleBit \
	--ds_config_path configs/zero3.json \
	--num_train_epochs 5.0 \
	--per_device_train_batch_size 4 \
	--lr 4e-05 \
	--warmup_ratio 0.02 \
	--l2l_loss_scale 10.0 \
	--report wandb \
	--quant_func SmoothSign \
	--quant_mod LittleBitLinear \
	--residual True \
	--eff_bit 1.0 \
	--kv_factor 1.0 \
	--min_split_dim 8
```

Adjust the command for common setups:

- To enable LittleBit-2 joint iterative quantization initialization, pass `--use_itq True`.
- To train on a single GPU, set `--num_gpus=1` and omit `--ds_config_path`.
- To target a sub-1-bit budget such as 0.1 bits per weight, set `--eff_bit 0.1`.
- To log locally without Weights & Biases, set `--report tensorboard`.
- To load a model repository that requires custom code, pass `--trust_remote_code True`.
- To reuse a prepacked `Dataset.save_to_disk` directory instead of the tokenizer-hash cache, pass `--dataset_dir /path/to/dataset`.
- To lower peak VRAM on small GPUs, pass `--ce_chunk_size 256` to chunk the KD KL loss at a small recompute cost, and `--empty_cache_steps N` to clear cached GPU memory every `N` optimizer steps. Both default to `0`.

## Evaluate a checkpoint

Evaluate a trained checkpoint on perplexity and zero-shot benchmarks. `eval.py` reads `littlebit_config.json` from the checkpoint directory automatically.

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py \
	--model_id ./outputs/Llama-2-7b-LittleBit \
	--seqlen 2048 \
	--ppl_task wikitext2,c4 \
	--zeroshot_task boolq,piqa,hellaswag,winogrande,arc_easy,arc_challenge,openbookqa
```

Adjust `eval.py` for other setups:

- To evaluate an unquantized Hugging Face model as a baseline, pass `--fp_eval True` and set `--model_id` to the base model repository.
- When an older checkpoint lacks `littlebit_config.json` and quantization entries in `config.json`, pass `--quant_func`, `--eff_bit`, `--residual`, and `--kv_factor` explicitly.
- To evaluate a model repository that requires custom code, pass `--trust_remote_code True`.

## Load or share a checkpoint

`transformers` does not register LittleBit's quantized layers, so load saved checkpoints with `LittleBitModel` instead of `AutoModelForCausalLM`. Pass `trust_remote_code=True` only for checkpoints that require custom model code.

```python
from quantization.hub import LittleBitModel

model = LittleBitModel.from_pretrained("./outputs/Llama-2-7b-LittleBit")
model.push_to_hub("username/Llama-2-7b-LittleBit")
```

---

## Cite this work

Use the following BibTeX entries to cite LittleBit-2 and LittleBit:

```bibtex
@inproceedings{lee2026littlebit2,
	title={{LittleBit-2}: Maximizing the Spectral Energy Gain in Sub-1-Bit {LLMs} via Latent Geometry Alignment},
	author={Lee, Banseok and Kim, Youngmin},
	booktitle={Proceedings of the 43rd International Conference on Machine Learning},
	year={2026}
}
```

```bibtex
@article{lee2025littlebit,
	title={{LittleBit}: Ultra Low-Bit Quantization via Latent Factorization},
	author={Lee, Banseok and Kim, Dongkyu and You, Youngcheon and Kim, Youngmin},
	journal={Advances in Neural Information Processing Systems},
	volume={38},
	pages={116379--116411},
	year={2025}
}
```

## Star history

<div align="center">
<a href="https://www.star-history.com/?repos=SamsungLabs%2FLittleBit&amp;type=date&amp;legend=top-left">
	<picture>
		<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=SamsungLabs/LittleBit&amp;type=date&amp;legend=top-left&amp;theme=dark">
		<img src="https://api.star-history.com/chart?repos=SamsungLabs/LittleBit&amp;type=date&amp;legend=top-left" alt="GitHub stars for SamsungLabs/LittleBit over time">
	</picture>
</a>
</div>

## License

This project is licensed under the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) license.
