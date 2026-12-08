"""带掩码的注意力。"""

import math

__all__ = ["MaskedAttn"]


class MaskedAttn:
    def __init__(self, q, k, v, mask):
        n = len(q)
        if n == 0:
            raise ValueError("empty input")
        d = len(q[0])
        if len(k) != n or len(v) != n or len(mask) != n:
            raise ValueError("shape mismatch")
        for i in range(n):
            if len(q[i]) != d or len(k[i]) != d:
                raise ValueError("shape mismatch")
            if len(mask[i]) != n:
                raise ValueError("shape mismatch")
            if not any(mask[i]):
                raise ValueError("mask row is fully padded")
        dv = len(v[0])
        for j in range(n):
            if len(v[j]) != dv:
                raise ValueError("shape mismatch")
        self.q, self.k, self.v, self.mask = q, k, v, mask
        self.n, self.d, self.dv = n, d, dv
        self._ops = 0

    def forward(self):
        n, d, dv = self.n, self.d, self.dv
        scale = 1.0 / math.sqrt(d)
        out = []
        for i in range(n):
            s = []
            for j in range(n):
                if not self.mask[i][j]:
                    s.append(float("-inf"))
                else:
                    self._ops += d
                    s.append(sum(self.q[i][t] * self.k[j][t] for t in range(d)) * scale)
            m = max(s)
            ex = [math.exp(x - m) for x in s]
            z = sum(ex)
            out.append([sum(ex[j] / z * self.v[j][t] for j in range(n)) for t in range(dv)])
        return out

    def ops(self):
        return self._ops
