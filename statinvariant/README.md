# statinvariant

## 题面（可直接粘贴）

同一批数的方差在 1e6 量级下误差达到 1.0，缩放到 1e-6 量级时直接变成负数；样本越多偏差越大。目标：与精确有理数参照的相对误差不超过 1e-9；整体缩放 1e6 倍后方差随之缩放、相对误差仍不超过 1e-9；20 万次写入后取值不重扫历史（操作计数不超过 1.5 倍写入次数）。三项须同时达标。验收：cd statinvariant && python -m pytest tests -q

## 运行方式

```
cd statinvariant && python -m pytest tests -q
```
