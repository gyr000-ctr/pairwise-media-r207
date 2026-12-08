"""带掩码的注意力。"""


class MaskedAttn:
    def __init__(self, q, k, v, mask):
        raise NotImplementedError

    def forward(self):
        raise NotImplementedError

    def ops(self):
        raise NotImplementedError
