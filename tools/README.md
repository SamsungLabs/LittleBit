# Trace a Llama‑2‑7B retrain across Transformers versions

The probe runs the LittleBit README's BF16 QAT and DeepSpeed ZeRO‑3 recipe on four GPUs. It stops after four optimizer steps by default and writes one JSON trace per rank. It keeps the five-epoch schedule and the 2% warmup from the full run.

## Run both versions

Use the same four GPUs and the same local model snapshot for both runs. Rank 0 hashes the checkpoint shards before training so the comparator can check that both runs used the same weights. Provide the existing README `c4_wiki` cache saved by `prepare_dataset`. Pass the leaf directory with the packed dataset, such as `c4_wiki/<tokenizer-hash>`. The probe reads the dataset directly so both versions see the same token IDs.

Create one Python environment with Transformers 4.51.3 and another with 5.25.1. In both, use the same CUDA build of PyTorch and the same versions of DeepSpeed, Accelerate and Datasets. The local CPU check used PyTorch 2.8.0, DeepSpeed 0.20.2, Accelerate 1.13.0 and Datasets 3.4.1. Build DeepSpeed's CPU Adam extension for the installed PyTorch if your environment does not already have it.

Run from the checkout root. Use fresh output directories.

~~~bash
MODEL=/path/to/local/Llama-2-7b-hf-snapshot
DATA=/path/to/c4_wiki/tokenizer-hash

/path/to/hf4/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 \
  tools/trace_retrain.py --model-dir "$MODEL" --dataset-dir "$DATA" \
  --output-dir outputs/trace-hf4

/path/to/hf5/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 \
  tools/trace_retrain.py --model-dir "$MODEL" --dataset-dir "$DATA" \
  --output-dir outputs/trace-hf5

python tools/compare_retrain_traces.py outputs/trace-hf4 outputs/trace-hf5
~~~

The report identifies the first measured difference by optimizer step, stage and rank. It checks the teacher and student separately, compares SDPA input and output tensors, captures SDPA backward, and reads the monitored parameter's gradient and FP32 master weight from ZeRO‑3. The probe defaults to decoder layer 0. Use the same `--layer` in both commands to inspect another layer. A layer trace establishes the first difference among the tensors it measures.

The comparison checks exact tensor values by SHA-256. Reading those values copies tensors to the host and synchronizes the rank. The report includes changes in SDPA strides or call metadata. Stride and metadata changes do not count as numerical differences. The comparator returns 0 for matching values, 1 for a numerical difference, and 2 for incomplete traces or incompatible settings. Compare two repeats of the same version if you need to establish whether the difference repeats on that host.
