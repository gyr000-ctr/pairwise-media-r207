"""流式均值与方差。"""


class StreamStats:
    def __init__(self):
        raise NotImplementedError

    def push(self, x):
        raise NotImplementedError

    def result(self):
        raise NotImplementedError

    def ops(self):
        raise NotImplementedError
