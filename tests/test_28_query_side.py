"""Offline unit tests for Leg 28's centering and direction-projection helpers.

No model is loaded. The mechanism probe rests on two pure operations: a per-head centroid
(the common-mode to subtract) and the direction-projection q - (q.d)d. Both are checked on
constructed tensors.

    python -I tests/test_28_query_side.py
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


s28 = _load_script("28_query_side.py", "query_side")


def _close(a, b):
    return abs(a - b) < 1e-6


def test_project_out_parallel_vector_goes_to_zero():
    direction = torch.tensor([0.0, 1.0, 0.0])  # unit
    vector = torch.tensor([0.0, 5.0, 0.0])     # fully along d
    out = s28.project_out(vector, direction)
    assert _close(float(torch.linalg.vector_norm(out)), 0.0)


def test_project_out_orthogonal_vector_unchanged():
    direction = torch.tensor([0.0, 1.0, 0.0])
    vector = torch.tensor([3.0, 0.0, 4.0])     # orthogonal to d
    out = s28.project_out(vector, direction)
    assert _close(float(out[0]), 3.0) and _close(float(out[1]), 0.0) and _close(float(out[2]), 4.0)


def test_project_out_removes_only_the_direction_component():
    direction = torch.tensor([1.0, 0.0, 0.0])
    vector = torch.tensor([7.0, 2.0, -1.0])    # d-component is 7
    out = s28.project_out(vector, direction)
    assert _close(float(out[0]), 0.0) and _close(float(out[1]), 2.0) and _close(float(out[2]), -1.0)
    # the removed part is exactly along d
    removed = vector - out
    assert _close(float(removed[0]), 7.0) and _close(float(removed[1]), 0.0)


def test_per_head_centroid_averages_over_positions():
    # one layer, two heads, three positions, head_dim 2
    layer_store = torch.tensor([
        [[0.0, 0.0], [2.0, 0.0], [4.0, 6.0]],   # head 0: mean over pos 1,2 = (3,3)
        [[9.0, 9.0], [1.0, 1.0], [3.0, 3.0]],   # head 1: mean over pos 1,2 = (2,2)
    ])  # shape [2 heads, 3 pos, 2 dim]
    store = {0: layer_store}
    centroid = s28.per_head_centroid(store, [1, 2], 1, 2, 2)
    assert _close(float(centroid[0][0, 0]), 3.0) and _close(float(centroid[0][0, 1]), 3.0)
    assert _close(float(centroid[0][1, 0]), 2.0) and _close(float(centroid[0][1, 1]), 2.0)


def test_unit_or_none():
    assert s28.unit_or_none(torch.tensor([0.0, 0.0, 0.0])) is None
    unit = s28.unit_or_none(torch.tensor([0.0, 3.0, 4.0]))
    assert _close(float(torch.linalg.vector_norm(unit)), 1.0)


def _run_all():
    passed = 0
    failed = 0
    for name in sorted(dir(sys.modules[__name__])):
        if not name.startswith("test_"):
            continue
        try:
            getattr(sys.modules[__name__], name)()
            print("PASS %s" % name)
            passed = passed + 1
        except AssertionError as error:
            print("FAIL %s: %s" % (name, error))
            failed = failed + 1
    print("\n%d passed, %d failed" % (passed, failed))
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
