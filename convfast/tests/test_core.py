import json
import math
import os
import random
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from convfast import Conv1D
from convfast.core import ConvBaseline



def _raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


import tracemalloc

from convfast import Conv1D
from convfast.core import ConvBaseline

X = [float((i * 7) % 11) - 5.0 for i in range(64)]
BIG = [float((i * 13) % 17) - 8.0 for i in range(50000)]
K = [0.1, 0.2, 0.4, 0.2, 0.1]
KZ = [0.1, 0.0, 0.3, 0.0, 0.6]


def _ref(x, k):
    n = len(x)
    m = len(k)
    half = m // 2
    out = []
    for i in range(n):
        acc = 0.0
        for j in range(m):
            p = i + j - half
            if 0 <= p < n:
                acc += x[p] * k[j]
        out.append(acc)
    return out


def _peak(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


CASES = [
    ("first_point", lambda: abs(Conv1D(K).run(X)[0] - _ref(X, K)[0]) < 1e-12),
    ("last_point", lambda: abs(Conv1D(K).run(X)[-1] - _ref(X, K)[-1]) < 1e-12),
    ("all_points", lambda: all(abs(a - b) < 1e-12 for a, b in zip(Conv1D(K).run(X), _ref(X, K)))),
    ("kernel3", lambda: all(abs(a - b) < 1e-12 for a, b in zip(Conv1D([0.25, 0.5, 0.25]).run(X), _ref(X, [0.25, 0.5, 0.25])))),
    ("kernel11", lambda: all(abs(a - b) < 1e-12 for a, b in zip(Conv1D([0.02] * 11).run(X), _ref(X, [0.02] * 11)))),
    ("small_x", lambda: all(abs(a - b) < 1e-12 for a, b in zip(Conv1D(K).run([1.0, 2.0, 3.0]), _ref([1.0, 2.0, 3.0], K)))),
    ("kernel_with_zeros", lambda: all(abs(a - b) < 1e-12 for a, b in zip(Conv1D(KZ).run(X), _ref(X, KZ)))),
    ("empty_value", lambda: _raises(lambda: Conv1D(K).run([]), ValueError)),
    ("type_value", lambda: _raises(lambda: Conv1D(K).run("abc"), ValueError)),
    ("ops_big", lambda: (lambda c, b: (c.run(BIG), b.run(BIG), c.ops())[2] <= 0.65 * b.ops())(Conv1D(KZ), ConvBaseline(KZ))),
    ("ops_small", lambda: (lambda c, b: (c.run(X), b.run(X), c.ops())[2] <= 0.65 * b.ops())(Conv1D(KZ), ConvBaseline(KZ))),
    ("memory_big", lambda: _peak(lambda: Conv1D(K).run(BIG)) <= 2 * 1024 * 1024),
    ("memory_small", lambda: _peak(lambda: Conv1D(K).run(BIG[:5000])) <= 256 * 1024),
    ("large_correct", lambda: all(abs(a - b) < 1e-9 for a, b in zip(Conv1D(K).run(BIG[:500]), _ref(BIG[:500], K)))),
    ("neg_values", lambda: all(abs(a - b) < 1e-12 for a, b in zip(Conv1D([1.0, -1.0]).run([-1.0, 0.0, 1.0, 2.0]), _ref([-1.0, 0.0, 1.0, 2.0], [1.0, -1.0])))),
]





@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
