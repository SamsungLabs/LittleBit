"""Regression tests for opting in to repository code (trust_remote_code). Run with `python -m pytest tests`.

The "remote code" here only writes a marker file when it is imported.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization.hub import LittleBitModel  # noqa: E402
from utils import datautils  # noqa: E402

CUSTOM_CONFIG = '''
import os
from pathlib import Path
from transformers import PretrainedConfig

Path(os.environ["LB_REMOTE_CODE_MARKER"]).write_text("imported")


class MarkerConfig(PretrainedConfig):
    model_type = "lb_remote_code_test"
'''


def _checkpoint_with_custom_code(path):
    path.mkdir()
    (path / "configuration_marker.py").write_text(CUSTOM_CONFIG)
    (path / "config.json").write_text(json.dumps({
        "model_type": "lb_remote_code_test",
        "auto_map": {"AutoConfig": "configuration_marker.MarkerConfig"},
    }))


def test_checkpoint_code_is_not_run_by_default(tmp_path, monkeypatch):
    marker = tmp_path / "marker"
    monkeypatch.setenv("LB_REMOTE_CODE_MARKER", str(marker))
    _checkpoint_with_custom_code(tmp_path / "ckpt")

    with pytest.raises(ValueError, match="trust_remote_code"):
        LittleBitModel.from_pretrained(str(tmp_path / "ckpt"), torch_dtype=torch.float32, device="cpu")

    assert not marker.exists()


def test_load_tokenizer_does_not_trust_remote_code_by_default(monkeypatch):
    calls = []

    class _Tokenizer:
        pad_token = "<pad>"

    def fake_from_pretrained(model_id, **kwargs):
        calls.append(kwargs)
        return _Tokenizer()

    monkeypatch.setattr(datautils.AutoTokenizer, "from_pretrained", fake_from_pretrained)

    datautils.load_tokenizer("some/model")
    datautils.load_tokenizer("some/model", trust_remote_code=True)

    assert [c["trust_remote_code"] for c in calls] == [False, True]
