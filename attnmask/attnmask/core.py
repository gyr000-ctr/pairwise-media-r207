"""带掩码的注意力。"""

import math


class MaskedAttn:
    def __init__(self, q, k, v, mask):
        self.q = q
        self.k = k
        self.v = v
        self.mask = mask
        self._ops = 0

    def forward(self):
        n = len(self.q)
        d = len(self.q[0])
        out = []
        for i in range(n):
            row = []
            for j in range(n):
                s = 0.0
                for t in range(d):
                    s += self.q[i][t] * self.k[j][t]
                    self._ops += 1
                row.append(s)
            m = max(row)
            ex = [math.exp(x - m) for x in row]
            z = sum(ex) or 1.0
            w = [x / z for x in ex]
            for j, keep in enumerate(self.mask[i]):
                if not keep:
                    w[j] = 0.0
            acc = [0.0] * len(self.v[0])
            for j, wj in enumerate(w):
                if wj:
                    for t in range(len(acc)):
                        acc[t] += wj * self.v[j][t]
            out.append(acc)
        return out

    def ops(self):
        return self._ops
