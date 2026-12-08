# convfast

## 题面（可直接粘贴）

朴素写法在首尾各 3 个点与参照差 0.2，乘法次数与示例实现一样多，内存随输入长度乘以核长增长。目标：与参照逐点误差不超过 1e-12；乘法次数不超过示例实现的 0.65 倍；处理 5 万点输入时额外峰值内存不超过 2 MB。三项须同时成立。验收：cd convfast && python -m pytest tests -q

## 运行方式

```
cd convfast && python -m pytest tests -q
```
