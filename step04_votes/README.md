# 04　多视角投票 → 可信像素

[总览](../README.md) · [投票源码](match_arc_pixels.py) · [查看器](view_vote.py) · [下一步](../step05_association/README.md)

在 LIMAP 根目录运行 `python ASL_pipeline/run.py 4`。第 2 步提供源帧弧组像素，第 3 步提供两帧的相机参数和光轴深度。目标是检查一处观测能否在其他视角得到几何支持。

![第 68 帧弧组和普通线的独立票图](../docs/figures/votes68.png)

**读图**　左图保留 2,234 个弧分支像素，右图保留 5,071 个直线分支像素。青色表示刚达到 5 票，紫红色表示累计投影贡献更多。两图使用同一色标，暗色背景表示未通过门槛。

## 弧组投票

记 $B_i$ 为使用第 $i$ 帧实测深度的反投影，$\pi_i$ 为投影，$Q$ 为像素取整。源像素 $p$ 向目标帧 $j$ 投票时依次计算

$$
X=B_i(p),\qquad q=Q(\pi_j(X)),\qquad p'=Q(\pi_i(B_j(q))).
$$

1. 检查深度有效、投影在相机前方且落在图内。
2. 比较 $X$ 在目标相机下的光轴深度与目标实测值，两者相差不超过 0.05 m。遮挡会使这一步失败。
3. 用目标实测深度重新反投影，默认要求 $p'=p$。通过后给 $V_j(q)$ 加一票。

全帧累计后将低于 5 票的位置清零，保存到 `output/04_votes/all/votes/<帧>.npy`。数组记录通过检验的投影贡献。**此时目标像素可能在弧组之外**，第 5 步才把非零票图与目标弧组相交。

**检查**　运行 `python ASL_pipeline/run.py votes` 查看结果。若单帧检测完整而票图大片缺失，先检查帧名、深度尺度和遮挡，再评估票数阈值。

## 普通直线

源码：[match_line_pixels.py](match_line_pixels.py)，运行 `python ASL_pipeline/run.py 4-lines`。

用 `non_asl_region.npy > 0` 选源像素，独立累计直线票图，复用上述几何检验。默认 `--min-votes 5`，过滤后写入 `output/04_votes/lines/votes/<帧>.npy`。第 5 步才与目标普通线区域图相交并分组。弧分支的同类参数名为 `--vote-thresh`。弧票和直线票分开保存，避免一条弧旁边的直边给它补票。

**检查**　运行 `python ASL_pipeline/run.py votes-lines`，把直线票数图抬到三维。`--no-window` 只导出 `04_votes/lines/vote_cloud.ply`。

[← 上一步](../step03_geometry/README.md) · [返回总览](../README.md)
