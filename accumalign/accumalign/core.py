"""批次聚合训练步。"""


class AccumTrainer:
    def __init__(self, weight, samples, batch_size, accum_steps, lr=0.1):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

    def metrics(self):
        raise NotImplementedError
