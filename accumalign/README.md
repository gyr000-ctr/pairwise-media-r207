# accumalign

## 题面（可直接粘贴）

直接用最朴素写法时，同一批数据分一次喂完与分四次喂完，参数结果相差 3e-3；带填充的样本还会让损失偏小。目标：任意批大小与填充比例下结果一致（相对差不超过 1e-12）；单次 step 的前向次数恰为样本数除以批大小向上取整；连续 50 步不发散、无 NaN。三项须同时成立，不接受用精度换速度或用速度换内存。验收：cd accumalign && python -m pytest tests -q

## 运行方式

```
cd accumalign && python -m pytest tests -q
```
