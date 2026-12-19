# 05　二维观测 → 跨视角三维簇

[总览](../README.md) · [像素筛选](assoc_arc_pixels.py) · [关联与裁决](assoc_arc_regions.py) · [下一步](../step06_fit/README.md)

在 LIMAP 根目录运行 `python ASL_pipeline/run.py 5`。一条观测由帧名和帧内弧组号共同标识。保留票图非零且属于弧组的像素，按组反投影。默认跳过有效弧像素不足 100 个的帧。

![两类三维簇在世界坐标 XY 平面上的俯视图](../docs/figures/clusters.png)

**读图**　将全部帧关联后，弧分支得到 97 个簇，直线分支得到 1,424 个簇。左下方的洗手盆轮廓在弧分支中清晰可见。颜色循环使用，俯视图还压缩了高度，判断是否同簇请查 region3d。

## 体素覆盖与冲突裁决

将三维点按 $v(X)=\lfloor X/h\rfloor$ 离散化，$h=8$ mm。设新观测和已有簇的体素集为 $A,B$，$D(B)$ 包含原体素和各自的 26 邻域。

$$
c(A,B)=\frac{|A\cap D(B)|}{|A|},\qquad
\max(c(A,B),c(B,A))\ge 0.6.
$$

例如短观测的 10 个体素有 8 个被长簇覆盖，即使长簇只有很小一部分可见，仍能成为候选。一个观测连到多个簇时记录合并冲突，同帧分离观测连到同一簇时检查拆分冲突。其他视角中同组支持合并，分组且间隔达到 3 cm 支持拆分，证据不足则弃权，平票倾向拆分。

| `output/05_association/` | 用途 |
|---|---|
| `clusters.npz` | `xyz` 为体素内真实点的均值，`region3d` 为对应簇号 |
| `lookup.json` | `to_3d` 从 `帧名\|局部编号` 查簇，`to_2d` 从簇找回各帧观测 |
| `conflicts.json` | 查看合并和拆分的依据 |

**检查**　运行 `python ASL_pipeline/run.py clusters` 查看簇。发现两条边粘连时，按簇号查回同帧观测，再核对冲突记录。第 6 步同时使用三维代表点和查回的二维像素。

**为什么墙角仍可能连在一起？** 如果多个视角都把两条墙边标为同一组，关联阶段就缺少拆分证据。即使体素在拐角处连通，也不能说明整簇服从同一条椭圆弧。见[墙角分割实例](../step06_fit/README.md#末端拟合优度与分割)。

## 普通直线

源码：[assoc_line_pixels.py](assoc_line_pixels.py)，运行 `python ASL_pipeline/run.py 5-lines`。

用普通线 `id` 替代弧组号，独立维护簇和索引。输出写到 `output/05_association/lines/`。查看三维簇运行 `python ASL_pipeline/run.py clusters-lines`。

**实际筛选**　将普通线背景 0 转成关联模块的背景值 −1，再用非零票图筛选。`--min-line-pixels 30` 限制整帧保留的普通线像素总数，单条线可以少于 30 个像素。后续复用体素覆盖和冲突裁决。

**几何检查**　`line_pair_compatible` 用 PCA 估计单位方向，要求无向夹角 $\arccos|d_A^Td_B|$ 不超过 8°，双向点到对方直线距离的中位数中较大者不超过 15 mm。当前关联流程没有调用该函数，近邻平行边仍可能合并。

**查看范围**　`clusters-lines` 单独显示直线簇。`clusters` 打开窗口时还会从默认输出目录加载已有的直线簇和 `06_fit/lines.json`。这些叠加层不会写进弧簇的 PLY。检查当前关联结果时，请留意叠加的线段是否来自旧拟合。

[← 上一步](../step04_votes/README.md) · [返回总览](../README.md)
