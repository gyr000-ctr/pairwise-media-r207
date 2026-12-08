"""流式 JSON 对象解析。"""


class StreamParser:
    def __init__(self):
        raise NotImplementedError

    def feed(self, chunk):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError

    def stats(self):
        raise NotImplementedError
