# 01　原图 → 距离场与方向场

[总览](../README.md) · [推理源码](infer_deeplsd.py) · [下一步](../step02_asl/README.md)

从 LIMAP 根目录运行 `python ASL_pipeline/run.py 1`。默认读取 Hypersim 的 cam_00 图像，转灰度后交给 DeepLSD。网络关闭线段检测，保留逐像素预测，让弧和普通线使用同一份输入。

![第 68 帧原图、距离场和方向场](../docs/figures/fields68.jpg)

**读图**　沿左下方洗手盆外沿看，距离场勾出边界，方向场的颜色随弧线变化。对照右侧柜门，直边上的方向更稳定。

| `output/01_fields/<帧>/` | 含义 |
|---|---|
| `df.npy` | 到附近线结构的预测距离，单位 px，越小越接近线 |
| `line_level.npy` | 局部线方向，单位 rad |
| `vis_field.jpg` | 从左到右为原图、距离场、方向场 |

两个数组均为 `float32`，形状为 $H\times W$。像素 $(u,v)$ 对应数组 `[v,u]`。无向直线的方向相差 $\pi$ 时等价，比较方向时可用 $\arccos|\cos(\theta_1-\theta_2)|$。

**检查**　在拼图中沿同一条边查看距离和方向。直边附近方向应稳定，弧边方向应逐渐变化。远离边缘处的方向值参考意义较小。已有缓存时默认跳过，更新权重后用 `python ASL_pipeline/run.py 1 --overwrite` 重算。
