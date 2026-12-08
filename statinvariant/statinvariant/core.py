"""流式均值与方差。"""


class StreamStats:
    def __init__(self):
        self._data = []
        self._ops = 0

    def push(self, x):
        self._data.append(x)

    def result(self):
        n = len(self._data)
        s = 0.0
        ss = 0.0
        for v in self._data:
            self._ops += 1
            s += v
            ss += v * v
        if n == 0:
            return (0.0, 0.0)
        mean = s / n
        return (mean, ss / n - mean * mean)

    def ops(self):
        return self._ops
