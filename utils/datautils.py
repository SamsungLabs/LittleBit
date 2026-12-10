# -----------------------------------------------------------------------------
# The following code is derived from a repository licensed under the MIT License.
#
# Copyright (c) 2024 Dongwon Jo
#
# Modified by Dongkyu Kim in 2026 (Samsung Electronics Co., Ltd.)
#   - Added prepare_dataset() with tokenizer hash-based caching
#   - Added load_tokenizer() with Fast/Slow tokenizer fallback
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# -----------------------------------------------------------------------------

import os
import random
import re
import hashlib
from itertools import chain

import datasets
import numpy as np
import torch
from datasets import Dataset, concatenate_datasets, load_dataset, load_from_disk
from transformers import AutoTokenizer

from utils.misc import setup_logger

logger = setup_logger(__name__)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_dataset(args, tokenizer):
    dataset_dir = getattr(args, "dataset_dir", None)
    if dataset_dir is not None:
        dataset_dir = str(dataset_dir).strip()
        if not dataset_dir:
            raise ValueError("--dataset_dir must be a non-empty path")
        logger.info(f"Loading prepared dataset from disk at '{dataset_dir}'")
        loaded = load_from_disk(dataset_dir)
        if not isinstance(loaded, Dataset):
            raise ValueError(f"--dataset_dir must point to a datasets.Dataset, got {type(loaded).__name__}")
        return loaded

    try:
        if tokenizer.is_fast:
            hash_tokenizer = AutoTokenizer.from_pretrained(
                tokenizer.name_or_path, use_fast=False,
                trust_remote_code=getattr(args, "trust_remote_code", False))
            text = hash_tokenizer.__repr__()
        else:
            text = tokenizer.__repr__()

    except Exception as e:
        logger.warning(f"Failed to load Slow tokenizer for hashing ({e}). Using current repr with regex hack.")
        text = tokenizer.__repr__()
        text = re.sub(r"TokenizerFast", "Tokenizer", text)
        text = re.sub(r"use_fast=True", "use_fast=False", text)

    hash_key = re.sub(r"name_or_path=[^,]+,?\s*", "", text)

    hash_value = hashlib.sha256(hash_key.encode()).hexdigest()[:7]
    dataset = os.path.join(args.data_root, args.dataset, hash_value)

    logger.info(f"Attempting to load dataset from disk at '{dataset}'")
    try:
        datasets = load_from_disk(dataset)
        logger.info(f"Successfully loaded dataset from disk at '{dataset}'")
    except (FileNotFoundError, OSError) as e:
        logger.warning(f"Failed to load dataset from disk at '{dataset}': {e}")
        logger.info("Generating new dataset using get_qat_dataset")
        datasets = get_qat_dataset(args.dataset, tokenizer)
        datasets.save_to_disk(dataset)
        logger.info(f"Dataset saved to disk at '{dataset}'")
        with open(os.path.join(dataset, "tokenizer_info"), "w") as f:
            f.write(hash_key)
    return datasets


def load_tokenizer(model_id, trust_remote_code=False):
    # trust_remote_code runs Python code from the model repository; the supported model families do not need it.
    try:
        print(f"Loading Fast Tokenizer for {model_id}...")
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=trust_remote_code)
    except (OSError, TypeError, ValueError) as err:
        if not trust_remote_code and "trust_remote_code" in str(err):
            raise
        print(f"Fast Tokenizer not found. Falling back to Slow Tokenizer for {model_id}...")
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False, trust_remote_code=trust_remote_code)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def get_qat_dataset(name, tokenizer):
    if name == "wikitext2":
        data = get_wikitext2_train(tokenizer=tokenizer)
    elif name == "c4":
        data = get_c4_train(tokenizer=tokenizer)
    elif name == "c4_wiki":
        data = get_c4_wiki_train(tokenizer=tokenizer)
    return data


def get_eval_loaders(name, tokenizer):
    # Use the tokenizer as given. eval.py passes this same object to lm-eval afterwards, so
    # overriding its BOS/EOS ids here would change the zero-shot run as well (issue #31).
    if 'wikitext2' in name:
        return get_wikitext2(tokenizer)
    if 'ptb' in name:
        if 'new' in name:
            return get_ptb_new(tokenizer)
        return get_ptb(tokenizer)
    if 'c4' in name:
        if 'new' in name:
            return get_c4_new(tokenizer)
        return get_c4(tokenizer)


def get_wikitext2_train(tokenizer, seed=0, seqlen=2048):
    dataset = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="train",
    )

    wikitext_dataset = datasets.Dataset.from_dict(
        {
            "text": [
                # https://github.com/IST-DASLab/gptq/blob/main/datautils.py#L10
                "\n\n".join(dataset["text"])
            ],
        }, )

    # Hacks to get around the `remove_columns` to be used later.
    wikitext_dataset = (
        wikitext_dataset  # type: ignore
        .add_column(name="timestamp", column=wikitext_dataset["text"]).add_column(name="url",
                                                                                  column=wikitext_dataset["text"]))
    column_names = list(wikitext_dataset.features)
    text_column_name = "text" if "text" in column_names else column_names[0]

    def tokenize_function(examples):
        return tokenizer(examples[text_column_name])

    tokenized_datasets = wikitext_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=column_names,
    )

    block_size = 2048

    def group_texts(examples):
        # Concatenate all texts.
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
        # customize this part to your needs.
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        # Split by chunks of max_len.
        result = {
            k: [t[i:i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    processed_dataset = tokenized_datasets.map(
        group_texts,
        batched=True,
    )
    return processed_dataset


def get_c4_train(tokenizer, seed=0, seqlen=2048):
    raw_datasets = load_dataset(
        "allenai/c4",
        #"allenai--c4",
        data_files={
            "train": "en/c4-train.00000-of-01024.json.gz",
            "validation": "en/c4-validation.00000-of-00008.json.gz",
        },
    )
    _wikitext_dataset = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="test",
    )
    # Hacks to be consistent with other works' preprocessing.
    wikitext_dataset = datasets.Dataset.from_dict(
        {
            "text": [
                # https://github.com/IST-DASLab/gptq/blob/main/datautils.py#L10
                "\n\n".join(_wikitext_dataset["text"])
            ],
        }, )

    wikitext_dataset = (
        wikitext_dataset  # type: ignore
        .add_column(name="timestamp", column=wikitext_dataset["text"]).add_column(name="url",
                                                                                  column=wikitext_dataset["text"]))

    raw_datasets["wikitext"] = wikitext_dataset

    column_names = list(raw_datasets["train"].features)
    text_column_name = "text" if "text" in column_names else column_names[0]

    def tokenize_function(examples):
        return tokenizer(examples[text_column_name])

    tokenized_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        remove_columns=column_names,
    )

    block_size = 2048

    def group_texts(examples):
        # Concatenate all texts.
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
        # customize this part to your needs.
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        # Split by chunks of max_len.
        result = {
            k: [t[i:i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    processed_dataset = tokenized_datasets.map(
        group_texts,
        batched=True,
    )
    return processed_dataset["train"]


def get_c4_wiki_train(tokenizer, seed=0, seqlen=2048):
    raw_datasets = load_dataset(
        "allenai/c4",
        #"allenai--c4",
        data_files={
            "train": "en/c4-train.00000-of-01024.json.gz",
            "validation": "en/c4-validation.00000-of-00008.json.gz",
        },
    )
    _wikitext_dataset_train = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="train",
    )
    _wikitext_dataset_eval = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="test",
    )
    # Hacks to be consistent with other works' preprocessing.
    wikitext_dataset_train = datasets.Dataset.from_dict(
        {
            "text": [
                # https://github.com/IST-DASLab/gptq/blob/main/datautils.py#L10
                "\n\n".join(_wikitext_dataset_train["text"])
            ],
        }, )
    wikitext_dataset_eval = datasets.Dataset.from_dict(
        {
            "text": [
                # https://github.com/IST-DASLab/gptq/blob/main/datautils.py#L10
                "\n\n".join(_wikitext_dataset_eval["text"])
            ],
        }, )

    wikitext_dataset_train = (
        wikitext_dataset_train  # type: ignore
        .add_column(name="timestamp", column=[None for _ in range(len(wikitext_dataset_train["text"]))
                                              ]).add_column(name="url", column=wikitext_dataset_train["text"]))
    wikitext_dataset_eval = (
        wikitext_dataset_eval  # type: ignore
        .add_column(name="timestamp",
                    column=wikitext_dataset_eval["text"]).add_column(name="url", column=wikitext_dataset_eval["text"]))

    raw_datasets["train"] = concatenate_datasets([raw_datasets["train"], wikitext_dataset_train])
    raw_datasets["wikitext"] = wikitext_dataset_eval

    column_names = list(raw_datasets["train"].features)
    text_column_name = "text" if "text" in column_names else column_names[0]

    def tokenize_function(examples):
        return tokenizer(examples[text_column_name])

    tokenized_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        remove_columns=column_names,
    )

    block_size = 2048

    def group_texts(examples):
        # Concatenate all texts.
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the small remainder, we could add padding if the model supported it instead of this drop, you can
        # customize this part to your needs.
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        # Split by chunks of max_len.
        result = {
            k: [t[i:i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    processed_dataset = tokenized_datasets.map(
        group_texts,
        batched=True,
    )
    return processed_dataset["train"]


def get_wikitext2(tokenizer, seqlen=2048):
    testdata = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="test",
    )

    testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")

    return testenc


def get_ptb(tokenizer, seqlen=2048):
    valdata = load_dataset('ptb_text_only', 'penn_treebank', split='validation')
    testenc = tokenizer("\n\n".join(valdata['sentence']), return_tensors='pt')

    return testenc


def get_c4(tokenizer, seqlen=2048):
    valdata = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
                           split='validation')
    import random
    random.seed(0)
    valenc = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(valdata) - 1)
            tmp = tokenizer(valdata[i]['text'], return_tensors='pt')
            extra_tokens = tmp.input_ids.shape[1] - seqlen
            if extra_tokens >= 0:
                break
        # Keep the historical offset range and RNG draw for every longer document.
        i = random.randint(0, extra_tokens - 1) if extra_tokens else 0
        j = i + seqlen
        valenc.append(tmp.input_ids[:, i:j])
    valenc = torch.hstack(valenc)

    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids

    valenc = TokenizerWrapper(valenc)

    return valenc


def get_ptb_new(tokenizer, seqlen=2048):
    testdata = load_dataset('ptb_text_only', 'penn_treebank', split='test')
    testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt')

    return testenc


def get_c4_new(tokenizer, seqlen=2048):
    valdata = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
                           split='validation')

    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seqlen)]

    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids

    valenc = TokenizerWrapper(valenc)

    return valenc
