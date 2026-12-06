"""Regression tests for the pytorch_model.bin fallback (issue #42). Run with `python -m pytest tests`.

The "payload" here only appends to a list; it stands in for any callable a pickle can reference.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantization.utils.quant_util import _load_and_process_state_dict  # noqa: E402

CALLS = []


def _record_call():
    CALLS.append("called")
    return "payload"


class _Payload:
    def __reduce__(self):
        return (_record_call, ())


def test_plain_tensor_bin_still_loads(tmp_path):
    torch.save({"w": torch.ones(2, 3)}, tmp_path / "pytorch_model.bin")

    state_dict, was_unpacked = _load_and_process_state_dict(str(tmp_path), torch.float32)

    assert not was_unpacked
    assert torch.equal(state_dict["w"], torch.ones(2, 3))


def test_legacy_non_zip_bin_loads_without_mmap(tmp_path):
    torch.save({"w": torch.arange(4.0)}, tmp_path / "pytorch_model.bin", _use_new_zipfile_serialization=False)

    state_dict, _ = _load_and_process_state_dict(str(tmp_path), torch.float32)

    assert torch.equal(state_dict["w"], torch.arange(4.0))


def test_bin_with_arbitrary_objects_is_refused_without_running_them(tmp_path):
    CALLS.clear()
    torch.save({"w": torch.ones(1), "extra": _Payload()}, tmp_path / "pytorch_model.bin")

    with pytest.raises(RuntimeError, match="weights_only=True"):
        _load_and_process_state_dict(str(tmp_path), torch.float32)

    assert CALLS == []
