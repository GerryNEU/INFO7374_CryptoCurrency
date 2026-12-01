import random
import sys

import numpy as np

from src.seed import set_seed


def _draws():
    return random.random(), np.random.rand(3).tolist()


def test_set_seed_is_deterministic():
    set_seed(42)
    a = _draws()
    set_seed(42)
    b = _draws()
    assert a == b
    set_seed(43)
    assert _draws() != a


def test_set_seed_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` raise ImportError
    set_seed(1)
