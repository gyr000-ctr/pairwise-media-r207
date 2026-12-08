"""批次聚合训练步。"""


class AccumTrainer:
    def __init__(self, weight, samples, batch_size, accum_steps, lr=0.1):
        self.w = weight
        self.samples = samples
        self.batch = batch_size
        self.accum = accum_steps
        self.lr = lr
        self._calls = 0

    def _g(self, item):
        xs, mask, ys = item
        num = 0.0
        den = 0
        for x, y in zip(xs, ys):
            den += 1
            num += 2.0 * x * (self.w * x - y)
        return num / den if den else 0.0

    def step(self):
        gs = []
        for item in self.samples:
            gs.append(self._g(item))
            self._calls += 1
        g = sum(gs) / len(gs) if gs else 0.0
        self.w -= self.lr * g
        return (0.0, abs(g))

    def metrics(self):
        return (self._calls, self.w)
