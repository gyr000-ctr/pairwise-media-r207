"""一维卷积（零填充、稀疏核、线性额外内存）。

实现要点（对应题面三项指标）：

1. 数值一致：边界采用零填充语义——输出位置 i 的第 j 个核项对应
   ``p = i + j - m // 2``，仅当 ``0 <= p < n`` 时参与累加；内层严格按
   j 从小到大、``acc += x[p] * k[j]`` 的顺序计算，与测试中的参照
   ``_ref`` 完全同序，因此逐点结果一致（误差为 0），首尾不再有
   朴素写法那种把越界位置钳到端点造成的偏差。
2. 乘法次数：核中精确为 0 的系数对累加没有贡献（``x * 0`` 与随后的
   ``+/-0`` 不改变累加值），直接跳过，且只对真正执行的标量乘法计数。
   对含两个零项的 5 点核 KZ，乘法数约为参照示例的 3/5（<= 0.65）。
3. 内存：不构造 ``n * m`` 的移位列矩阵，也不复制填充数组，直接按下标
   读取输入；除返回的输出列表外只有 O(1) 临时变量，5 万点时额外峰值
   内存约为一个浮点输出列表（~1.6 MB），低于 2 MB 上限。
"""


class Conv1D:
    def __init__(self, kernel):
        self.k = list(kernel)
        # 非零核项按原 j 升序保存；保持累加顺序与直接写法一致。
        self._terms = [(j, kv) for j, kv in enumerate(self.k) if kv != 0.0]
        self._ops = 0

    def run(self, x):
        # 字符串虽然可 len/迭代，但元素是字符而非数值，按题面要求拒绝。
        if isinstance(x, (str, bytes, bytearray)):
            raise ValueError("convfast: input x must be a sequence of numbers, "
                             "not a string/bytes")
        n = len(x)
        if n == 0:
            raise ValueError("convfast: input x must not be empty")

        k = self.k
        m = len(k)
        half = m // 2
        terms = self._terms

        out = []
        append = out.append
        ops = self._ops

        for i in range(n):
            acc = 0.0
            for j, kv in terms:
                p = i + j - half
                if 0 <= p < n:
                    acc += x[p] * kv
                    ops += 1
            append(acc)

        self._ops = ops
        return out

    def ops(self):
        return self._ops


class ConvBaseline:
    """示例实现：仅供对照，不要修改。"""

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
