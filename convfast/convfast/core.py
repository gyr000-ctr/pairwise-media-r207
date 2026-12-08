"""一维卷积。"""


class Conv1D:
    def __init__(self, kernel):
        self.k = list(kernel)
        self._ops = 0

    def run(self, x):
        n = len(x)
        m = len(self.k)
        half = m // 2
        cols = []
        for j in range(m):
            for i in range(n):
                pos = i + j - half
                if pos < 0:
                    pos = 0
                if pos > n - 1:
                    pos = n - 1
                cols.append(x[pos])
        rows = [cols[i * n:(i + 1) * n] for i in range(m)]
        out = []
        for i in range(n):
            acc = 0.0
            for j in range(m):
                acc += rows[j][i] * self.k[j]
                self._ops += 1
            out.append(acc)
        return out

    def ops(self):
        return self._ops


"""示例实现：仅供对照，不要修改。"""


class ConvBaseline:
    def __init__(self, kernel):
        self.k = list(kernel)
        self._ops = 0

    def run(self, x):
        n = len(x)
        m = len(self.k)
        half = m // 2
        padded = [0.0] * half + list(x) + [0.0] * half
        out = []
        for i in range(n):
            acc = 0.0
            for j in range(m):
                acc += padded[i + j] * self.k[j]
                self._ops += 1
            out.append(acc)
        return out

    def ops(self):
        return self._ops
