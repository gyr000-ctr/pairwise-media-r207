# attnmask

## 题面（可直接粘贴）

带填充的注意力在整行被填充时输出 NaN，部分填充时被填充位置仍分到 0.3 的权重，与参照相差 2 倍。目标：被填充位置权重恰好为 0、每行权重和为 1（误差不超过 1e-12）；输出与参照逐元素误差不超过 1e-12；打分次数不超过 2 倍（行数乘行数乘维度）。三项须同时成立。验收：cd attnmask && python -m pytest tests -q

## 运行方式

```
cd attnmask && python -m pytest tests -q
```
