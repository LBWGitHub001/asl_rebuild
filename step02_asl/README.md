# 02　线场 → 弧组与普通直线

[总览](../README.md) · [提取入口](extract_asl_deeplsd.py) · [区域生长](generateEllipseCandidates.py) · [下一步](../step03_geometry/README.md)

在 LIMAP 根目录运行 `python ASL_pipeline/run.py 2 --native-only`，同时提取 ASL 和同源普通线。输出位于 `output/02_asl/<帧>/`。

![第 68 帧的弧组与同源普通直线](../docs/figures/groups68.jpg)

**读图**　橙色为弧组，青色为普通线。洗手盆外沿由多段 ASL 组成，柜门和地砖边缘主要进入直线分支。此时所有编号都只在当前帧内有效。

1. 读取距离场和方向场。令 $x=1-d_f/\max(Q_{99}(d_f),10^{-6})$，用 $5\,\mathrm{clip}(x^5,0,1)$ 给靠近线的像素更高权重，按局部方向一致性生长区域。
2. 将区域分成前后两半，检查两半相对整体方向的偏转和弯曲极性。通过弧判定的区域进入 ASL 分支，其余区域作为普通线候选。
3. 两支都检查矩形支撑密度和误检数，默认密度至少 0.7，且 $-\log_{10}(\mathrm{NFA})>0$。普通线单独细化，ASL 再按方向连续性分组。落单的 ASL 不会自动转成普通线。

| 类型 | 从像素 $(u,v)$ 查回观测 |
|---|---|
| ASL | `region.npy[v,u]` 得到正整数 $k$，用零基索引 $k-1$ 查 `asl_segments.csv` 的数据行，再由 `asl_groups.json` 找组 |
| 同源普通线 | `non_asl_region.npy[v,u]` 得到正整数 $k$，直接匹配 `non_asl_segments.csv` 中的 `id=k`，读取端点、方向、长度、宽度和支撑像素数 |

两张图中 0 均为背景。编号只在当前帧和当前类型内有效。直线分支用普通线的区域图投票，CSV 端点供拟合和检查使用。

**检查**　`vis_non_asl.jpg` 单独显示普通线，`vis_asl_native.jpg` 用青色画普通线、橙色画弧组。这里的 `--min-line-length` 只控制显示。默认完整运行还会生成独立检测的 `straight_segments.csv`，它没有上述区域编号对应关系。两套检测的比较方法见 [MPG-LSD 对照](../docs/MPG_LSD.md)。

## ASL 分组语义检验

[语义检查](semantic_groups.py) 在 `groupLSs()` 生成有序候选组后、覆盖角过滤前执行。只比较同帧的 SAM2 实例编号。对每条线取中间 75% 范围的 31 个点，沿两侧法向分别偏移 3、6、12、20、28 px。某实例至少在两个偏移距离上覆盖 70% 的采样点，才计入该侧的实例集合。

| 第 2 步参数 | 分组规则 |
|---|---|
| `--semantic-mode compatible`（默认） | 两侧分别维护组内已知实例的交集。任一侧已知且互斥时断开。未知侧不提供证据，也不会清空前段的约束 |
| `--semantic-mode strict` | 至少一侧有标签且两侧集合分别完全相同时才连接。缺少整帧掩码时报错 |
| `--semantic-mode off` | 使用原有几何分组，便于对照 |

默认读取 `output/semantic/npy/<帧>.npy`，形状为 `(实例数, 高, 宽)`。若该目录不存在且使用仓库自带的默认图像目录，则尝试 `ASL_extraction/sam2.1_hiera_large/npy/`。也可用 `--semantic-dir` 指定包含 `npy/` 的目录。默认模式缺少某帧掩码时保留该帧几何分组，尺寸不符时报错。

每帧的 `semantic_groups.json` 记录检验状态、发生拆分的原始组、各段两侧实例编号及拆分结果。拆分后重新计算覆盖角，默认滤去小于 1° 的组。落单线段仍保存在 `asl_segments.csv`，不会自动改为普通线。若两面墙共用一个掩码，此检查可能无法识别转角。

从仓库根目录执行 `python ASL_pipeline/run.py 2-6 --no-window` 可更新默认流程。对比其他模式时先运行 `python ASL_pipeline/run.py 2 --semantic-mode strict` 或 `off`，再运行 `python ASL_pipeline/run.py 4-6 --no-window`（需已有第 3 步几何）。模式和掩码变化会使相应帧的缓存失效。

[← 上一步](../step01_fields/README.md) · [返回总览](../README.md)
