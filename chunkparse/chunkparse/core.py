"""流式 JSON 对象解析。"""

import json


class StreamParser:
    def __init__(self):
        self._buf = b""
        self._all = b""
        self._ops = 0
        self._peak = 0

    def feed(self, chunk):
        self._buf += chunk
        self._all += chunk
        self._peak = max(self._peak, len(self._all))
        out = []
        while b"}" in self._buf:
            idx = self._buf.index(b"}")
            self._ops += len(self._all)
            try:
                out.append(json.loads(self._buf[:idx + 1].decode("utf-8")))
            except Exception:
                out.append({"bad": True})
            self._buf = self._buf[idx + 1:]
        return out

    def close(self):
        self._peak = max(self._peak, len(self._all))

    def stats(self):
        return (self._ops, self._peak)
