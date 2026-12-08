# statinvariant

## 题面（可直接粘贴）

直接按平方和求方差，在 1e6 量级下误差达到 1.0，缩放到 1e-6 量级时变成负数。目标：与精确有理数参照的相对误差不超过 1e-9；整体缩放 1e6 倍后方差随之缩放、相对误差仍不超过 1e-9；20 万次写入后取值不重扫历史（计数不超过 1.5 倍写入次数）。三项须同时成立。验收：cd statinvariant && python -m pytest tests -q

## 运行方式

```
cd statinvariant && python -m pytest tests -q
```
