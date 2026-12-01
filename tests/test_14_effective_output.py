"""Offline unit tests for script 14's per-head effective-output math.

No model is loaded: the per-head output vector W_O^h @ v and its norm are checked on
constructed tensors, and the per-head slice reconstruction is checked to recompose the
full dense output exactly.

    python -I tests/test_14_effective_output.py
"""
import importlib.util
import os
import sys

import numpy as np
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


eff = _load_script("14_effective_output.py", "effective_output")


def test_effective_output_vector_matches_manual_matmul():
    torch.manual_seed(0)
    hidden = 8
    head_dim = 4
    w_o_head = torch.randn(hidden, head_dim)
    value_vector = torch.randn(head_dim)
    out = eff.effective_output_vector(w_o_head, value_vector)
    manual = torch.zeros(hidden)
    for i in range(hidden):
        acc = 0.0
        for j in range(head_dim):
            acc = acc + float(w_o_head[i, j]) * float(value_vector[j])
        manual[i] = acc
    assert out.shape == (hidden,)
    assert torch.allclose(out, manual, atol=1e-5), (out, manual)
    expected_norm = float(torch.linalg.vector_norm(manual))
    got_norm = float(torch.linalg.vector_norm(out))
    assert abs(got_norm - expected_norm) < 1e-5, (got_norm, expected_norm)


def test_per_head_slices_reconstruct_full_dense_matmul():
    """sum_h context[:, h_slice] @ (W_O^h)^T == context @ dense_weight^T."""
    torch.manual_seed(1)
    hidden = 6
    head_dim = 3
    n_heads = 4
    seq = 5
    dense_weight = torch.randn(hidden, n_heads * head_dim)  # [hidden, n_heads*head_dim]
    context = torch.randn(seq, n_heads * head_dim)          # concatenated per-head context
    full = torch.matmul(context, dense_weight.transpose(0, 1))  # [seq, hidden]
    recon = torch.zeros(seq, hidden)
    for head_index in range(n_heads):
        start = head_index * head_dim
        end = start + head_dim
        w_o_head = dense_weight[:, start:end]              # [hidden, head_dim]
        context_head = context[:, start:end]               # [seq, head_dim]
        recon = recon + torch.matmul(context_head, w_o_head.transpose(0, 1))
    assert torch.allclose(full, recon, atol=1e-5), float((full - recon).abs().max())


def test_mean_over_mask_selects_group():
    array = np.array([[1.0, 2.0], [3.0, 4.0]])
    mask = np.array([[True, False], [False, True]])
    sink_mean, sink_n = eff.mean_over_mask(array, mask, True)
    ord_mean, ord_n = eff.mean_over_mask(array, mask, False)
    assert sink_n == 2 and ord_n == 2
    assert abs(sink_mean - (1.0 + 4.0) / 2) < 1e-9
    assert abs(ord_mean - (2.0 + 3.0) / 2) < 1e-9


def _run_all():
    passed = 0
    failed = 0
    for name in sorted(dir(sys.modules[__name__])):
        if not name.startswith("test_"):
            continue
        func = getattr(sys.modules[__name__], name)
        try:
            func()
            print(f"PASS {name}")
            passed = passed + 1
        except AssertionError as error:
            print(f"FAIL {name}: {error}")
            failed = failed + 1
    print(f"\n{passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
