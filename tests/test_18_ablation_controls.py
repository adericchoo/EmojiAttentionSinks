"""Offline unit tests for script 18's cross-vs-self attention masking.

No model is loaded: the row selection and the masked softmax are checked on a
constructed score tensor.

    python -I tests/test_18_ablation_controls.py
"""
import importlib.util
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _load_script(filename, name):
    path = os.path.join(ROOT, "scripts", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ctl = _load_script("18_ablation_controls.py", "ablation_controls")


def test_rows_to_mask_exempts_the_self_row():
    # square attention (one forward pass): query position == row index
    all_rows = ctl._rows_to_mask(4, 4, 2, False)
    assert all_rows == [0, 1, 2, 3]
    cross_rows = ctl._rows_to_mask(4, 4, 2, True)
    assert cross_rows == [0, 1, 3], cross_rows  # row 2 (the self row) is kept


def _controller(mode, key_index, exempt_self, n_heads):
    controller = ctl.ControlController(1, n_heads)
    flags = [[True] * n_heads]
    controller.set(mode, key_index, flags, exempt_self)
    controller._layer_index = 0
    return controller


def test_pre_inf_zeros_the_key_on_all_rows():
    torch.manual_seed(0)
    scores = torch.randn(1, 2, 4, 4)
    controller = _controller("pre_inf", 1, False, 2)
    weights = ctl._control_softmax(scores, controller)
    # key 1 weight is ~0 on every head and row; rows still sum to 1
    assert float(weights[:, :, :, 1].abs().max()) < 1e-6
    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_cross_only_keeps_the_self_row():
    torch.manual_seed(1)
    scores = torch.randn(1, 2, 4, 4)
    controller = _controller("pre_inf", 1, True, 2)
    weights = ctl._control_softmax(scores, controller)
    # self row is query position == key_index == 1 -> row 1 keeps a nonzero key-1 weight
    assert float(weights[0, 0, 1, 1]) > 0.0
    # a cross row (row 3) has key-1 masked to 0
    assert float(weights[0, 0, 3, 1]) < 1e-6


def test_post_zero_renormalises():
    torch.manual_seed(2)
    scores = torch.randn(1, 1, 3, 3)
    controller = _controller("post_zero", 0, False, 1)
    weights = ctl._control_softmax(scores, controller)
    assert float(weights[:, :, :, 0].abs().max()) < 1e-6
    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def _run_all():
    passed = 0
    failed = 0
    for name in sorted(dir(sys.modules[__name__])):
        if not name.startswith("test_"):
            continue
        try:
            getattr(sys.modules[__name__], name)()
            print(f"PASS {name}")
            passed = passed + 1
        except AssertionError as error:
            print(f"FAIL {name}: {error}")
            failed = failed + 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
