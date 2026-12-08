"""流式均值与方差。

实现要点
--------
1. **Welford 在线递推**：每次 ``push`` 只更新计数、均值与离差平方和三个
   聚合量，不保存历史；``result`` 为 O(1) 读取，调用多少次都不会重扫历史。
   ``ops()`` 只按有效写入次数计数（每接受一个样本计 1），读取不计数，
   因此 20 万次写入后 ``ops() == 写入次数 <= 1.5 * 写入次数``。

2. **锚点平移（scale anchor）**：以第一个样本 ``a`` 为固定原点，在
   ``y = x - a`` 上做 Welford。方差具有平移不变性，而 ``y`` 的量级只取决于
   数据自身的波动幅度，不再被 ``x`` 的绝对量级（如 1e6、1e12）主导，
   从根上避免“大偏移 + 小波动”时均值/离差在大数浮点分辨率下丢精度。
   尺度整体缩放时 ``y`` 同步缩放，方差自然按缩放因子平方变化，相对误差不变。

3. **Kahan 补偿求和**：均值更新与 M2 累加均带补偿项，长流（20 万次）下
   进一步压住顺序求和的舍入累积。

4. **严格输入校验**：布尔值（``bool`` 是 ``int`` 子类）、非数值、
   NaN/±Inf 一律抛 ``ValueError``。

样本方差使用无偏估计（ddof=1），与测试中 ``Fraction`` 有理数参照一致。
"""

import math

__all__ = ["StreamStats"]


class StreamStats:
    def __init__(self):
        self._n = 0              # 已接受的样本数
        self._anchor = None      # 平移原点（第一个样本）
        self._mean = 0.0         # 平移坐标下的当前均值（Kahan 主累加器）
        self._mean_c = 0.0       # 均值累加的舍入补偿
        self._m2 = 0.0           # 平移坐标下的 Welford 离差平方和
        self._m2_c = 0.0         # M2 累加的舍入补偿
        self._ops = 0             # 有效写入计数
        self._infinite = False   # 方差已超出 float64 可表示范围

    def push(self, x):
        # bool 是 int 的子类，必须先于数值类型判断显式拒绝。
        if isinstance(x, bool):
            raise ValueError("boolean is not a valid sample")
        if not isinstance(x, (int, float)):
            raise ValueError("sample must be a real number")
        xf = float(x)
        if not math.isfinite(xf):
            raise ValueError("sample must be finite")

        self._ops += 1
        if self._n == 0:
            self._anchor = xf
        self._n += 1

        # 极端异号大数相减可能溢出；此时真实方差已超出 float64 范围，
        # 直接标记为无穷，避免补偿项参与 inf-inf 产生 NaN。
        y = xf - self._anchor
        if not math.isfinite(y):
            self._infinite = True
            self._m2 = math.inf
            return
        if self._infinite:
            return

        # Welford 递推（作用于平移后的 y，方差与原坐标相同）。
        delta_old = y - self._mean

        # 带 Kahan 补偿的均值更新：mean <- mean + (y - mean) / n。
        step = delta_old / self._n
        yk = step - self._mean_c
        new_mean = self._mean + yk
        self._mean_c = (new_mean - self._mean) - yk
        self._mean = new_mean

        # 用新均值求 delta_new，累积 delta_old * delta_new。
        delta_new = y - self._mean
        term = delta_old * delta_new

        # 带 Kahan 补偿的 M2 求和，保住每次加法丢失的低位。
        y2 = term - self._m2_c
        new_m2 = self._m2 + y2
        self._m2_c = (new_m2 - self._m2) - y2
        self._m2 = new_m2

    def result(self):
        n = self._n
        if n == 0:
            return 0.0, 0.0
        mean = self._anchor + self._mean
        if self._infinite:
            return mean, math.inf
        if n == 1:
            return mean, 0.0
        # 无偏样本方差（ddof=1），与 tests 中 Fraction 参照一致。
        variance = self._m2 / (n - 1)
        # 数值上 M2 恒非负；此处仅作舍入安全网，保证不返回负方差。
        if variance < 0.0:
            variance = 0.0
        return mean, variance

    def ops(self):
        return self._ops
