# chunkparse

## 题面（可直接粘贴）

整块喂入能解析出 3 个对象，逐字节喂入只剩 2 个，切点落在字符串中间时直接抛异常。目标：任意切分下的事件序列与整块喂入逐元素相等；每个字节平均扫描不超过 8 次；200 KB 输入时缓冲峰值不超过 4096 字节。三项须同时成立。验收：cd chunkparse && python -m pytest tests -q

## 运行方式

```
cd chunkparse && python -m pytest tests -q
```
