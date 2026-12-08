# chunkparse

## 题面（可直接粘贴）

同一段 JSON 流整块喂入能得到 3 个对象，切成 1 字节一段喂入却只得到 2 个，有时直接抛异常；切点落在字符串中间更差。目标：任意切分下事件序列与整块喂入逐元素相等；每个输入字节平均扫描次数不超过 8 次；输入 200 KB 时缓冲峰值不超过 4096 字节。三项须同时达标。验收：cd chunkparse && python -m pytest tests -q

## 运行方式

```
cd chunkparse && python -m pytest tests -q
```
