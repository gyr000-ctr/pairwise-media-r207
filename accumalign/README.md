# accumalign

## 题面（可直接粘贴）

同一批数据分一次喂完与分四次喂完，参数结果相差 3e-3，要求不超过 1e-12。带填充的样本会让损失偏小，填充越多偏得越多。目标：任意批大小与填充比例下结果一致（相对差不超过 1e-12）；单次 step 的前向次数必须恰好等于样本数除以批大小向上取整；连续 50 步不漂移（与逐样本精确计算的结果一致，且无 NaN）。三项须同时达标。验收：cd accumalign && python -m pytest tests -q

## 运行方式

```
cd accumalign && python -m pytest tests -q
```
