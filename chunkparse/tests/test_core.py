import json
import math
import os
import random
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunkparse import StreamParser



def _raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


import json
import random

from chunkparse import StreamParser


def _text(n):
    return "".join(json.dumps({"i": i, "s": "x}" * (i % 3)}) for i in range(n))


def _whole(data):
    p = StreamParser()
    out = list(p.feed(data))
    p.close()
    return out


def _split(data, cuts):
    p = StreamParser()
    out = []
    prev = 0
    for c in cuts:
        out.extend(p.feed(data[prev:c]))
        prev = c
    out.extend(p.feed(data[prev:]))
    p.close()
    return out


TEXT = _text(3)
DATA = TEXT.encode("utf-8")
EXPECT = [{"i": i, "s": "x}" * (i % 3)} for i in range(3)]


CASES = [
    ("whole_ok", lambda: _whole(DATA) == EXPECT),
    ("byte_by_byte", lambda: _split(DATA, list(range(1, len(DATA)))) == EXPECT),
    ("two_halves", lambda: _split(DATA, [len(DATA) // 2]) == EXPECT),
    ("at_brace", lambda: _split(DATA, [DATA.index(b"}") + 1]) == EXPECT),
    ("in_string", lambda: _split(DATA, [DATA.index(b"x") + 1]) == EXPECT),
    ("random_splits", lambda: all(_split(DATA, sorted(random.Random(s).sample(range(1, len(DATA)), 6))) == EXPECT for s in range(10))),
    ("nested", lambda: StreamParser().feed(b'{"a":{"b":1}}') == [{"a": {"b": 1}}]),
    ("brace_in_string", lambda: StreamParser().feed(b'{"a":"}"}') == [{"a": "}"}]),
    ("bad_chunk", lambda: _raises(lambda: StreamParser().feed("str"), ValueError)),
    ("many_objects", lambda: len(StreamParser().feed(_text(50).encode("utf-8"))) == 50),
    ("ops_big_chunk", lambda: (lambda p, d: ([p.feed(d[i:i + 64]) for i in range(0, len(d), 64)], p.stats()[0])[1])(StreamParser(), _text(2000).encode("utf-8")) <= 9 * len(_text(2000).encode("utf-8"))),
    ("peak_big", lambda: (lambda p, d: ([p.feed(d[i:i + 8]) for i in range(0, len(d), 8)], p.stats()[1])[1])(StreamParser(), _text(2000).encode("utf-8")) <= 4096),
    ("split_big", lambda: (lambda p, d: ([e for i in range(0, len(d), 8) for e in p.feed(d[i:i + 8])] == [{"i": i, "s": "x}" * (i % 3)} for i in range(50)]))(StreamParser(), _text(50).encode("utf-8"))),
    ("split_three_way", lambda: _split(DATA, [len(DATA) // 4, len(DATA) // 2, 3 * len(DATA) // 4]) == EXPECT),
    ("nested_three", lambda: StreamParser().feed(b'{"a":{"b":{"c":1}}}') == [{"a": {"b": {"c": 1}}}]),
]





@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
