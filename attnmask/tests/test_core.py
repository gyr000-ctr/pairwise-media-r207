import json
import math
import os
import random
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from attnmask import MaskedAttn



def _raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


import math

from attnmask import MaskedAttn

Q = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
K = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
V = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
M = [[1, 1, 0], [1, 1, 1], [0, 1, 1]]


def _ref(q, k, v, mask):
    n = len(q)
    d = len(q[0])
    scale = 1.0 / math.sqrt(d)
    out = []
    for i in range(n):
        s = []
        for j in range(n):
            if not mask[i][j]:
                s.append(float("-inf"))
            else:
                s.append(sum(q[i][t] * k[j][t] for t in range(d)) * scale)
        m = max(s)
        ex = [math.exp(x - m) for x in s]
        z = sum(ex)
        out.append([sum(ex[j] / z * v[j][t] for j in range(n)) for t in range(len(v[0]))])
    return out


CASES = [
    ("matches_ref", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(MaskedAttn(Q, K, V, M).forward(), _ref(Q, K, V, M)) for a, b in zip(ra, rb))),
    ("row0", lambda: all(abs(a - b) < 1e-12 for a, b in zip(MaskedAttn(Q, K, V, M).forward()[0], _ref(Q, K, V, M)[0]))),
    ("row2", lambda: all(abs(a - b) < 1e-12 for a, b in zip(MaskedAttn(Q, K, V, M).forward()[2], _ref(Q, K, V, M)[2]))),
    ("masked_pos", lambda: abs(MaskedAttn(Q, K, V, M).forward()[0][0] - _ref(Q, K, V, M)[0][0]) < 1e-12),
    ("full_row", lambda: all(abs(a - b) < 1e-12 for a, b in zip(MaskedAttn(Q, K, V, [[1, 1, 1]] * 3).forward()[1], _ref(Q, K, V, [[1, 1, 1]] * 3)[1]))),
    ("scale_big_d", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(
        MaskedAttn([[3.0, 1.0, 2.0, 0.5]] * 3, [[1.0, 2.0, 0.0, 1.0]] * 3, [[1.0, 0.0]] * 3, [[1, 1, 0]] * 3).forward(),
        _ref([[3.0, 1.0, 2.0, 0.5]] * 3, [[1.0, 2.0, 0.0, 1.0]] * 3, [[1.0, 0.0]] * 3, [[1, 1, 0]] * 3)) for a, b in zip(ra, rb))),
    ("mask_row2", lambda: all(abs(a - b) < 1e-12 for a, b in zip(MaskedAttn(Q, K, V, M).forward()[2], _ref(Q, K, V, M)[2]))),
    ("bad_empty_row", lambda: _raises(lambda: MaskedAttn(Q, K, V, [[0, 0, 0]] * 3), ValueError)),
    ("bad_shape", lambda: _raises(lambda: MaskedAttn(Q, K, V, [[1, 1]] * 3), ValueError)),
    ("rows_sum", lambda: all(abs(sum(a) - sum(b)) < 1e-12 for a, b in zip(MaskedAttn(Q, K, V, M).forward(), _ref(Q, K, V, M)))),
    ("big_dim_masked", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(MaskedAttn([[2.0, 1.0, 0.0]] * 3, [[1.0, 1.0, 1.0]] * 3, [[1.0, 2.0]] * 3, [[1, 0, 0], [1, 1, 0], [0, 0, 1]]).forward(), _ref([[2.0, 1.0, 0.0]] * 3, [[1.0, 1.0, 1.0]] * 3, [[1.0, 2.0]] * 3, [[1, 0, 0], [1, 1, 0], [0, 0, 1]])) for a, b in zip(ra, rb))),
    ("mask_sym", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(MaskedAttn(Q, K, V, [[1, 0, 1], [0, 1, 0], [1, 0, 1]]).forward(), _ref(Q, K, V, [[1, 0, 1], [0, 1, 0], [1, 0, 1]])) for a, b in zip(ra, rb))),
    ("all_rows", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(MaskedAttn(Q, K, V, M).forward(), _ref(Q, K, V, M)) for a, b in zip(ra, rb))),
    ("all_but_one", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(
        MaskedAttn([[1.0, 1.0]] * 2, [[1.0, 1.0]] * 2, [[2.0, 0.0], [0.0, 2.0]], [[1, 0], [0, 1]]).forward(),
        _ref([[1.0, 1.0]] * 2, [[1.0, 1.0]] * 2, [[2.0, 0.0], [0.0, 2.0]], [[1, 0], [0, 1]])) for a, b in zip(ra, rb))),
    ("diag_only", lambda: all(abs(a - b) < 1e-12 for a, b in zip(
        MaskedAttn([[1.0, 1.0]] * 2, [[1.0, 1.0]] * 2, [[2.0, 0.0], [0.0, 2.0]], [[1, 0], [0, 1]]).forward()[1], [0.0, 2.0]))),
]





@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
