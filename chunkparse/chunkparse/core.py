"""流式 JSON 对象解析。

``StreamParser`` 以字节为单位增量扫描一个由若干 JSON 对象首尾相接组成的
字节流。解析器是一个显式状态机：

* 每个输入字节只经过一次扫描（``stats()[0]`` 累计的就是喂入字节总数），
  任意切分方式下每个字节的平均扫描次数都是 1；
* 字符串内容、转义序列（含 ``\\uXXXX`` 与代理对）、UTF-8 多字节字符、
  数字与关键字的跨块状态全部保存在解析器内部，因此切点落在任何位置都与
  整块喂入得到逐元素相等的事件序列；
* 不缓存整个输入或整个对象：原始字节层面只保留当前数字/关键字 token 的
  累加缓冲，容器栈与正在构造的值属于输出状态而非输入缓冲，故 ``stats()[1]``
  报告的缓冲峰值始终很小。

``feed(chunk)`` 返回本次调用新完成的对象列表；``close()`` 结束流并校验
完整性（若末尾残留未完成的 token，会在 ``close()`` 中补全）。
"""

from __future__ import annotations

__all__ = ["StreamParser"]

# JSON 空白字节
_WS = frozenset((0x20, 0x09, 0x0A, 0x0D))  # space, tab, LF, CR

_LBRACE = ord("{")
_RBRACE = ord("}")
_LBRACK = ord("[")
_RBRACK = ord("]")
_QUOTE = ord('"')
_BACKSLASH = ord("\\")
_COLON = ord(":")
_COMMA = ord(",")
_MINUS = ord("-")
_PLUS = ord("+")
_DOT = ord(".")
_DIGIT_0 = ord("0")
_DIGIT_9 = ord("9")
_LOWER_A = ord("a")
_LOWER_Z = ord("z")
_UPPER_A = ord("A")
_UPPER_F = ord("F")
_LOWER_F = ord("f")
_E_LOWER = ord("e")
_E_UPPER = ord("E")


def _is_ws(b: int) -> bool:
    return b in _WS


def _is_digit(b: int) -> bool:
    return _DIGIT_0 <= b <= _DIGIT_9


def _is_hex(b: int) -> bool:
    return (
        _is_digit(b)
        or _UPPER_A <= b <= _UPPER_F
        or _LOWER_A <= b <= _LOWER_F
    )


def _hex_value(b: int) -> int:
    if _is_digit(b):
        return b - _DIGIT_0
    if _UPPER_A <= b <= _UPPER_F:
        return b - _UPPER_A + 10
    return b - _LOWER_A + 10


# 字符串中合法的单字符转义 -> 解码后的字符
_SIMPLE_ESCAPES = {
    _QUOTE: '"',
    _BACKSLASH: "\\",
    ord("/"): "/",
    ord("b"): "\b",
    ord("f"): "\f",
    ord("n"): "\n",
    ord("r"): "\r",
    ord("t"): "\t",
}


def _parse_number_token(raw: bytes):
    """按 JSON number 文法校验并转换 token，语义与 ``json.loads`` 一致。"""
    s = raw.decode("ascii")
    n = len(s)
    i = 0
    if i < n and s[i] == "-":
        i += 1
    if i >= n:
        raise ValueError("invalid JSON number: %r" % raw)

    # 整数部分：0 或 1-9 开头的数字串
    if s[i] == "0":
        i += 1
        if i < n and s[i].isdigit():
            raise ValueError("invalid JSON number: %r" % raw)
    else:
        if not ("1" <= s[i] <= "9"):
            raise ValueError("invalid JSON number: %r" % raw)
        while i < n and s[i].isdigit():
            i += 1

    # 小数部分
    if i < n and s[i] == ".":
        i += 1
        frac_start = i
        while i < n and s[i].isdigit():
            i += 1
        if i == frac_start:
            raise ValueError("invalid JSON number: %r" % raw)

    # 指数部分
    if i < n and s[i] in "eE":
        i += 1
        if i < n and s[i] in "+-":
            i += 1
        exp_start = i
        while i < n and s[i].isdigit():
            i += 1
        if i == exp_start:
            raise ValueError("invalid JSON number: %r" % raw)

    if i != n:
        raise ValueError("invalid JSON number: %r" % raw)

    if "." in s or "e" in s or "E" in s:
        return float(s)
    return int(s)


class StreamParser:
    """增量式流式 JSON 对象解析器。"""

    def __init__(self):
        self._closed = False
        # 本次 feed 新完成的事件列表
        self._batch: list = []

        # 容器栈帧：
        #   {"t": "o", "v": {…}, "k": 当前键|None,
        #    "st": "first"|"key"|"colon"|"val"|"after"}
        #   {"t": "a", "v": […], "st": "first"|"val"|"after"}
        self._stack: list[dict] = []

        # 当前词法状态：None（结构态）| "str" | "num" | "lit"
        self._lex: str | None = None

        # 当前数字 / 关键字 token 的原始字节（唯一的原始字节累加缓冲）
        self._tok = bytearray()

        # ---- 字符串扫描状态 ----
        self._s_parts: list[str] = []   # 已解码的字符串片段
        self._s_ctx: str | None = None  # "key"（对象键）| "value"
        self._s_esc: int = 0            # 0=普通内容 1=刚见反斜杠 2=\u 收 hex
        self._s_hex: int = 0            # \u 已收集的 hex 位数
        self._s_cp: int = 0            # \u 正在收集的码点
        self._s_hi: int | None = None  # 待与低代理项配对的高代理码点
        self._u8_need: int = 0         # UTF-8 多字节序列剩余续接字节数
        self._u8_cp: int = 0           # UTF-8 正在拼装的码点
        self._u8_len: int = 0          # 当前 UTF-8 序列总长度

        # ---- 统计 ----
        self._scans = 0   # 已扫描的输入字节总数
        self._peak = 0    # 原始字节缓冲的历史峰值

    # ------------------------------------------------------------------ API

    def feed(self, chunk):
        if isinstance(chunk, str):
            raise ValueError("feed() expects bytes-like input, got str")
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise ValueError("feed() expects bytes-like input, got %s"
                             % type(chunk).__name__)
        if self._closed:
            raise ValueError("StreamParser is closed")

        self._batch = []
        for b in chunk:
            self._scans += 1
            self._step(b)
        return self._batch

    def close(self):
        if self._closed:
            return []
        self._closed = True

        # 流末尾若恰好停在数字 / 关键字中间，按 EOF 结束该 token
        tail_start = len(self._batch)
        if self._lex == "num":
            self._finish_number()
        elif self._lex == "lit":
            self._finish_literal()

        if (self._lex == "str" or self._stack
                or self._s_esc != 0 or self._u8_need != 0):
            raise ValueError("JSON stream ended before the value completed")

        return self._batch[tail_start:]

    def stats(self):
        """返回 ``(累计扫描字节数, 原始字节缓冲峰值)``。"""
        return (self._scans, self._peak)

    # ------------------------------------------------------------- 主分发

    def _note_buffer(self) -> None:
        if len(self._tok) > self._peak:
            self._peak = len(self._tok)

    def _step(self, b: int) -> None:
        lex = self._lex
        if lex == "str":
            self._string_byte(b)
            return
        if lex == "num":
            if self._is_number_continuation(b):
                self._tok.append(b)
                self._note_buffer()
                return
            self._finish_number()
            self._structural(b)
            return
        if lex == "lit":
            if _LOWER_A <= b <= _LOWER_Z:
                self._tok.append(b)
                self._note_buffer()
                return
            self._finish_literal()
            self._structural(b)
            return
        self._structural(b)

    @staticmethod
    def _is_number_continuation(b: int) -> bool:
        return (_is_digit(b) or b in (_MINUS, _PLUS, _DOT,
                                      _E_LOWER, _E_UPPER))

    # ------------------------------------------------------------- 结构解析

    def _structural(self, b: int) -> None:
        if not self._stack:
            self._value_start(b)
            return

        fr = self._stack[-1]
        if fr["t"] == "o":
            st = fr["st"]
            if st == "first":
                # 刚打开 '{'：允许空对象 '}'，否则必须是键字符串
                if _is_ws(b):
                    return
                if b == _RBRACE:
                    self._stack.pop()
                    self._attach(fr["v"])
                elif b == _QUOTE:
                    self._start_string("key")
                else:
                    raise ValueError("expected object key or '}'")
                return

            if st == "key":
                # 逗号之后：必须是键字符串，不允许尾随逗号
                if _is_ws(b):
                    return
                if b == _QUOTE:
                    self._start_string("key")
                else:
                    raise ValueError("expected object key after ','")
                return

            if st == "colon":
                if _is_ws(b):
                    return
                if b == _COLON:
                    fr["st"] = "val"
                else:
                    raise ValueError("expected ':' after object key")
                return

            if st == "val":
                self._value_start(b)
                return

            # st == "after"：值已就位，等待 ',' 或 '}'
            if _is_ws(b):
                return
            if b == _COMMA:
                fr["st"] = "key"
            elif b == _RBRACE:
                self._stack.pop()
                self._attach(fr["v"])
            else:
                raise ValueError("expected ',' or '}' in object")
            return

        # 数组帧
        st = fr["st"]
        if st == "first":
            # 刚打开 '['：允许空数组 ']'，否则是第一个元素
            if _is_ws(b):
                return
            if b == _RBRACK:
                self._stack.pop()
                self._attach(fr["v"])
                return
            self._value_start(b)
            return

        if st == "val":
            # 逗号之后等待下一个元素；']' 会在 _value_start 中被拒绝
            self._value_start(b)
            return

        # st == "after"：元素已就位，等待 ',' 或 ']'
        if _is_ws(b):
            return
        if b == _COMMA:
            fr["st"] = "val"
        elif b == _RBRACK:
            self._stack.pop()
            self._attach(fr["v"])
        else:
            raise ValueError("expected ',' or ']' in array")

    def _value_start(self, b: int) -> None:
        if _is_ws(b):
            return
        if b == _LBRACE:
            self._stack.append({"t": "o", "v": {}, "k": None,
                               "st": "first"})
        elif b == _LBRACK:
            self._stack.append({"t": "a", "v": [], "st": "first"})
        elif b == _QUOTE:
            self._start_string("value")
        elif b in (ord("t"), ord("f"), ord("n")):
            self._lex = "lit"
            self._tok = bytearray([b])
            self._note_buffer()
        elif b == _MINUS or _is_digit(b):
            self._lex = "num"
            self._tok = bytearray([b])
            self._note_buffer()
        else:
            raise ValueError("unexpected byte %r at value position" % b)

    def _attach(self, value) -> None:
        """把一个已完成的值挂到当前容器，或作为顶层事件输出。"""
        if not self._stack:
            self._batch.append(value)
            return

        fr = self._stack[-1]
        if fr["t"] == "o":
            key = fr["k"]
            if key is None or fr["st"] != "val":
                raise ValueError("object value arrived without a pending key")
            fr["v"][key] = value
            fr["k"] = None
            fr["st"] = "after"
        else:
            fr["v"].append(value)
            fr["st"] = "after"

    # ------------------------------------------------------------- 字符串

    def _start_string(self, ctx: str) -> None:
        self._lex = "str"
        self._s_ctx = ctx
        self._s_parts = []
        self._s_esc = 0
        self._s_hex = 0
        self._s_cp = 0
        self._s_hi = None
        self._u8_need = 0
        self._u8_cp = 0
        self._u8_len = 0

    def _string_byte(self, b: int) -> None:
        # 1) UTF-8 多字节字面量序列的续接字节
        if self._u8_need:
            if not (0x80 <= b <= 0xBF):
                raise ValueError("invalid UTF-8 continuation in string")
            self._u8_cp = (self._u8_cp << 6) | (b & 0x3F)
            self._u8_need -= 1
            if self._u8_need == 0:
                cp = self._u8_cp
                length = self._u8_len
                if (0xD800 <= cp <= 0xDFFF or cp > 0x10FFFF
                        or (length == 2 and cp < 0x80)
                        or (length == 3 and cp < 0x800)
                        or (length == 4 and cp < 0x10000)):
                    raise ValueError("invalid UTF-8 sequence in string")
                self._s_parts.append(chr(cp))
            return

        # 2) 反斜杠后的转义字符
        if self._s_esc == 1:
            if b == ord("u"):
                self._s_esc = 2
                self._s_hex = 0
                self._s_cp = 0
            else:
                ch = _SIMPLE_ESCAPES.get(b)
                if ch is None:
                    raise ValueError("invalid escape sequence in string")
                self._s_parts.append(ch)
                self._s_esc = 0
            return

        # 3) \uXXXX 的四个 hex 位
        if self._s_esc == 2:
            if not _is_hex(b):
                raise ValueError("invalid \\u escape in string")
            self._s_cp = (self._s_cp << 4) | _hex_value(b)
            self._s_hex += 1
            if self._s_hex == 4:
                self._push_codepoint(self._s_cp)
                self._s_esc = 0
            return

        # 4) 普通内容
        if b == _QUOTE:
            self._finish_string()
            return
        if b == _BACKSLASH:
            self._s_esc = 1
            return
        if b < 0x80:
            self._s_parts.append(chr(b))
            return

        # UTF-8 引导字节
        if 0xC0 <= b <= 0xDF:
            self._u8_need = 1
            self._u8_cp = b & 0x1F
            self._u8_len = 2
        elif 0xE0 <= b <= 0xEF:
            self._u8_need = 2
            self._u8_cp = b & 0x0F
            self._u8_len = 3
        elif 0xF0 <= b <= 0xF7:
            self._u8_need = 3
            self._u8_cp = b & 0x07
            self._u8_len = 4
        else:
            raise ValueError("invalid UTF-8 lead byte in JSON string")

    def _push_codepoint(self, cp: int) -> None:
        """放入一个 ``\\uXXXX`` 码点，正确配对 UTF-16 代理对（与 json 一致）。"""
        hi = self._s_hi
        if hi is not None:
            if 0xDC00 <= cp <= 0xDFFF:
                combined = (0x10000
                            + ((hi - 0xD800) << 10)
                            + (cp - 0xDC00))
                self._s_parts.append(chr(combined))
                self._s_hi = None
                return
            # 高代理后不是低代理：json 会保留孤立高代理
            self._s_parts.append(chr(hi))
            self._s_hi = None

        if 0xD800 <= cp <= 0xDBFF:
            self._s_hi = cp
        else:
            self._s_parts.append(chr(cp))

    def _finish_string(self) -> None:
        if self._s_hi is not None:
            self._s_parts.append(chr(self._s_hi))
            self._s_hi = None

        value = "".join(self._s_parts)
        ctx = self._s_ctx

        self._lex = None
        self._s_parts = []
        self._s_ctx = None
        self._s_esc = 0
        self._s_hex = 0
        self._s_cp = 0
        self._u8_need = 0
        self._u8_cp = 0
        self._u8_len = 0

        if ctx == "key":
            fr = self._stack[-1]
            fr["k"] = value
            fr["st"] = "colon"
        else:
            self._attach(value)

    # ------------------------------------------------------------- 标量收尾

    def _finish_number(self) -> None:
        raw = bytes(self._tok)
        try:
            value = _parse_number_token(raw)
        except ValueError as exc:
            raise ValueError("invalid JSON number %r" % raw) from exc
        self._lex = None
        self._tok = bytearray()
        self._attach(value)

    def _finish_literal(self) -> None:
        word = bytes(self._tok)
        if word == b"true":
            value = True
        elif word == b"false":
            value = False
        elif word == b"null":
            value = None
        else:
            raise ValueError("invalid JSON literal %r" % word)
        self._lex = None
        self._tok = bytearray()
        self._attach(value)
