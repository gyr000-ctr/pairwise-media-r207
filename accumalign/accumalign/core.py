"""批次聚合训练步。

对齐目标
--------
同一份样本无论按多大的 ``batch_size`` 切块、无论序列里带多少
``mask=0`` 的填充位，单个 step 归约出的损失与梯度都必须与“一次性
在全部有效 token 上做精确归约”完全一致（相对差远小于 1e-12）。

做法
----
* 每个 step 把 ``samples`` 按 ``batch_size`` 切成
  ``ceil(len(samples) / batch_size)`` 个微批，每个微批恰好对应一次
  前向（``_forward_batch`` 内计数一次），因此前向次数与批大小严格
  满足题面公式。
* 归约以**有效 token 数**为分母：只统计 ``mask == 1`` 的 token，
  填充位既不进入分子也不进入分母。每个有效 token 权重相同，所以
  微批切分方式（每批样本数不同、最后一批不满）不影响结果。
* 分子求和使用 :func:`math.fsum`（精确部分和算法），跨微批的部分和
  再次 ``fsum`` 合并，消除累加顺序带来的浮点差异，保证任意批大小 /
  填充比例下轨迹逐位（或近乎逐位）一致。
* 每个 step 只做一次参数更新，更新量即全量有效 token 的平均梯度；
  ``accum_steps`` 与 ``batch_size`` 一样属于训练配置，这里保持校验
  与存储，实际的“累积对齐”由微批归约的正确加权完成。
"""

import math


class AccumTrainer:
    def __init__(self, weight, samples, batch_size, accum_steps, lr=0.1):
        # ---- 参数校验：所有非法配置在构造期抛 ValueError ----
        try:
            n_samples = len(samples)
        except TypeError as exc:
            raise ValueError("samples 必须是样本序列") from exc
        if n_samples == 0:
            raise ValueError("samples 不能为空")
        if batch_size < 1:
            raise ValueError("batch_size 必须是 >= 1 的整数")
        if accum_steps < 1:
            raise ValueError("accum_steps 必须是 >= 1 的整数")
        if lr < 0 or not math.isfinite(lr):
            raise ValueError("lr 必须是非负有限数")

        # mask 必须是 0/1 二值序列；像 2 这种“真值但非二值”的掩码
        # 属于非法输入（填充语义只能由 0 表达）。
        for sample in samples:
            try:
                _xs, _mask, _ys = sample
            except (TypeError, ValueError) as exc:
                raise ValueError("每个样本必须是 (xs, mask, ys) 三元组") from exc
            for m in _mask:
                if m not in (0, 1):
                    raise ValueError("mask 元素只能是 0 或 1，填充位记为 0")

        self.w = float(weight)
        self.samples = samples
        self.batch_size = batch_size
        self.accum_steps = accum_steps
        self.lr = float(lr)

        # 兼容早期实现的属性命名。
        self.batch = batch_size
        self.accum = accum_steps

        self._forward_calls = 0

    def _forward_batch(self, batch):
        """对一个微批执行一次前向并完成该批的 token 级归约。

        返回 ``(loss_num, grad_num, n_valid)``：
        ``loss_num = Σ (w*x - y)^2``、
        ``grad_num = Σ 2*x*(w*x - y)``，
        均只累加 ``mask == 1`` 的有效 token；``n_valid`` 是有效
        token 数（整数，精确）。

        每调用一次本方法即视为发生一次前向，调用计数在此递增。
        """
        loss_terms = []
        grad_terms = []
        n_valid = 0
        w = self.w

        for xs, mask, ys in batch:
            # 与参考归约保持相同的 zip/运算顺序；填充位由 mask 排除。
            for x, m, y in zip(xs, mask, ys):
                if m:
                    err = w * x - y
                    loss_terms.append(err * err)
                    grad_terms.append(2.0 * x * err)
                    n_valid += 1

        self._forward_calls += 1
        return math.fsum(loss_terms), math.fsum(grad_terms), n_valid

    def step(self):
        """跑完整批数据的一次对齐训练步，返回 ``(loss, abs(grad))``。

        损失/梯度都在本步更新前的 ``self.w`` 上计算；随后执行且仅
        执行一次 SGD 更新 ``w -= lr * grad``。
        """
        n_samples = len(self.samples)
        batch_size = self.batch_size

        loss_parts = []
        grad_parts = []
        n_valid_total = 0

        # 切片数恰好为 ceil(n_samples / batch_size)，每片一次前向。
        for start in range(0, n_samples, batch_size):
            batch = self.samples[start:start + batch_size]
            loss_num, grad_num, n_valid = self._forward_batch(batch)
            loss_parts.append(loss_num)
            grad_parts.append(grad_num)
            n_valid_total += n_valid

        # 全部是填充 token 时没有监督信号：与参考 helper 一样返回 0，
        # 权重保持不变，避免除零 / NaN。
        if n_valid_total == 0:
            loss = 0.0
            grad = 0.0
        else:
            loss = math.fsum(loss_parts) / n_valid_total
            grad = math.fsum(grad_parts) / n_valid_total

        self.w -= self.lr * grad
        return loss, abs(grad)

    def metrics(self):
        """返回 ``(累计前向次数, 当前权重)``。"""
        return self._forward_calls, self.w
