import json
import math
import os
import random
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from accumalign import AccumTrainer



def _raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


from accumalign import AccumTrainer

SAMPLES = [
    ([1.0, 2.0, 3.0], [1, 1, 0], [1.0, 2.0, 3.0]),
    ([0.5, -1.0, 2.0], [1, 0, 1], [0.4, -1.0, 2.2]),
    ([2.0, 0.0, 1.5], [1, 1, 1], [1.8, 0.1, 1.4]),
    ([-1.0, 3.0, 0.5], [0, 1, 1], [-1.0, 3.1, 0.6]),
    ([1.5, 1.5, 1.5], [1, 1, 1], [1.4, 1.6, 1.5]),
]


def _grad(w, samples):
    num = 0.0
    den = 0
    for xs, mask, ys in samples:
        for x, m, y in zip(xs, mask, ys):
            if m:
                den += 1
                num += 2.0 * x * (w * x - y)
    return num / den if den else 0.0


def _w_after(w, samples, steps, lr):
    for _ in range(steps):
        w -= lr * _grad(w, samples)
    return w


def _loss(w, samples):
    num = 0.0
    den = 0
    for xs, mask, ys in samples:
        for x, m, y in zip(xs, mask, ys):
            if m:
                den += 1
                num += (w * x - y) ** 2
    return num / den if den else 0.0


CASES = [
    ("grad_b2", lambda: abs(AccumTrainer(0.0, SAMPLES, 2, 2).step()[1] - abs(_grad(0.0, SAMPLES))) < 1e-12),
    ("grad_b5", lambda: abs(AccumTrainer(0.7, SAMPLES, 5, 1).step()[1] - abs(_grad(0.7, SAMPLES))) < 1e-12),
    ("grad_b1", lambda: abs(AccumTrainer(0.3, SAMPLES, 1, 4).step()[1] - abs(_grad(0.3, SAMPLES))) < 1e-12),
    ("loss_b2", lambda: abs(AccumTrainer(0.5, SAMPLES, 2, 2).step()[0] - _loss(0.5, SAMPLES)) < 1e-12),
    ("loss_b5", lambda: abs(AccumTrainer(-0.4, SAMPLES, 5, 3).step()[0] - _loss(-0.4, SAMPLES)) < 1e-12),
    ("grad_b3", lambda: abs(AccumTrainer(0.2, SAMPLES, 3, 2).step()[1] - abs(_grad(0.2, SAMPLES))) < 1e-12),
    ("bad_empty", lambda: _raises(lambda: AccumTrainer(0.0, [], 2, 2), ValueError)),
    ("bad_batch", lambda: _raises(lambda: AccumTrainer(0.0, SAMPLES, 0, 2), ValueError)),
    ("bad_accum", lambda: _raises(lambda: AccumTrainer(0.0, SAMPLES, 2, 0), ValueError)),
    ("bad_lr", lambda: _raises(lambda: AccumTrainer(0.0, SAMPLES, 2, 2, -1.0), ValueError)),
    ("calls_b2", lambda: (lambda t: (t.step(), t.metrics()[0])[1])(AccumTrainer(0.0, SAMPLES, 2, 2)) == 3),
    ("calls_b5", lambda: (lambda t: (t.step(), t.metrics()[0])[1])(AccumTrainer(0.0, SAMPLES, 5, 1)) == 1),
    ("calls_after_two", lambda: (lambda t: (t.step(), t.step(), t.metrics()[0])[2])(AccumTrainer(0.0, SAMPLES, 3, 1)) == 4),
    ("weight_after", lambda: abs((lambda t: ([t.step() for _ in range(5)], t.metrics()[1])[1])(AccumTrainer(1.0, SAMPLES, 2, 2, 0.1)) - _w_after(1.0, SAMPLES, 5, 0.1)) < 1e-12),
    ("bad_mask", lambda: _raises(lambda: AccumTrainer(0.0, [([1.0], [2], [1.0])], 1, 1), ValueError)),
]





@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
