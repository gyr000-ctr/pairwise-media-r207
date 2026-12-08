import json
import math
import os
import random
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from statinvariant import StreamStats



def _raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


from fractions import Fraction

from statinvariant import StreamStats

DATA = [1000000.0 + (i % 97) * 0.5 for i in range(200)]
SMALL = [1e-6 + (i % 13) * 1e-9 for i in range(200)]


def _exact(values):
    n = len(values)
    fs = [Fraction(repr(v)) for v in values]
    mean = sum(fs) / n
    var = sum((v - mean) ** 2 for v in fs) / (n - 1)
    return (float(mean), float(var))


def _run(values):
    s = StreamStats()
    for v in values:
        s.push(v)
    return s


CASES = [
    ("var_other", lambda: abs(_run([1000.0 + (i % 31) * 0.25 for i in range(150)]).result()[1] - _exact([1000.0 + (i % 31) * 0.25 for i in range(150)])[1]) / abs(_exact([1000.0 + (i % 31) * 0.25 for i in range(150)])[1]) < 1e-9),
    ("var_big", lambda: abs(_run(DATA).result()[1] - _exact(DATA)[1]) / abs(_exact(DATA)[1]) < 1e-9),
    ("var_small", lambda: abs(_run(SMALL).result()[1] - _exact(SMALL)[1]) / abs(_exact(SMALL)[1]) < 1e-9),
    ("pair_three", lambda: abs(_run([1.0, 2.0, 3.0]).result()[1] - 1.0) < 1e-12),
    ("scale_match", lambda: abs(_run(DATA).result()[1] - _run([v * 1e6 for v in DATA]).result()[1] / 1e12) / abs(_run(DATA).result()[1]) < 1e-9),
    ("bad_str", lambda: _raises(lambda: StreamStats().push("x"), ValueError)),
    ("bad_neg_inf", lambda: _raises(lambda: StreamStats().push(float("-inf")), ValueError)),
    ("pair_two", lambda: abs(_run([1.0, 3.0]).result()[1] - 2.0) < 1e-12),
    ("bad_bool", lambda: _raises(lambda: StreamStats().push(True), ValueError)),
    ("bad_nan", lambda: _raises(lambda: StreamStats().push(float("nan")), ValueError)),
    ("bad_inf", lambda: _raises(lambda: StreamStats().push(float("inf")), ValueError)),
    ("ops_one_pass", lambda: (lambda s: ([s.push(float(i % 50)) for i in range(1000)], s.result(), s.result(), s.ops())[3])(StreamStats()) <= 1500),
    ("scale_small2", lambda: abs(_run([v * 1e-6 for v in SMALL]).result()[1] - _exact([v * 1e-6 for v in SMALL])[1]) / abs(_exact([v * 1e-6 for v in SMALL])[1]) < 1e-9),
    ("big_stream_var", lambda: (lambda s: ([s.push(float(i % 13)) for i in range(200000)], abs(s.result()[1] - _exact([float(i % 13) for i in range(200000)])[1]) / _exact([float(i % 13) for i in range(200000)])[1] < 1e-6)[1])(StreamStats())),
    ("welford_case", lambda: (lambda s: ([s.push(v) for v in [1e9, 1e9 + 1, 1e9 + 2]], abs(s.result()[1] - 1.0) < 1e-9)[1])(StreamStats())),
]





@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
