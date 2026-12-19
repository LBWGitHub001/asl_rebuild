"""按双向三维覆盖率评价有限模型，尝试用两条线段解释低分簇。"""

import numpy as np
from scipy.spatial import cKDTree


def _sample(vertices):
    """沿折线按弧长等距采样，避免椭圆长短轴造成采样偏差。"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / 0.004)) + 1))
    return np.column_stack(
        [np.interp(t, s, col) for col in np.asarray(vertices).T]
    )


def _score(points, pieces):
    """分别衡量每段的点云支撑率及整个模型对原簇的覆盖率。"""
    tree = cKDTree(points)
    hits = [tree.query(piece)[0] <= 0.03 for piece in pieces]
    support = float(np.mean(np.concatenate(hits)))
    coverage = float(
        np.mean(cKDTree(np.vstack(pieces)).query(points)[0] <= 0.03)
    )
    return dict(
        support=support,
        coverage=coverage,
        min_support=float(min(map(np.mean, hits))),
        f1=2 * support * coverage / max(support + coverage, 1e-12),
    )


def _two_lines(points, min_length):
    """逐次提取主直线，仅移除连续内点，避免跨空白连接两段。"""
    from ASL_pipeline.step06_fit.fit_assoc_lines import fit_line_ransac

    required = max(6, int(np.ceil(0.1 * len(points))))
    segments = []
    for _ in range(2):
        if len(points) < required:
            return []
        c, d = fit_line_ransac(points, n_iter=512)
        t = (points - c) @ d
        ids = np.flatnonzero(
            np.linalg.norm(np.cross(points - c, d), axis=1) <= 0.015
        )
        if len(ids) < required:
            return []
        ids = ids[np.argsort(t[ids])]
        gaps = np.flatnonzero(np.diff(t[ids]) > 0.08) + 1
        group = max(np.split(ids, gaps), key=len)
        if len(group) < required:
            return []
        lo, hi = t[group[[0, -1]]]
        if hi - lo + 1e-9 < min_length or hi <= lo:
            return []
        segments.append(
            dict(
                start=(c + lo * d).tolist(),
                end=(c + hi * d).tolist(),
                length_m=float(hi - lo),
                inliers=len(group),
            )
        )
        points = np.delete(points, group, axis=0)
    return segments


def evaluate(row, points, curves, threshold, min_length):
    """在相同的原始点上比较父模型与两条子线，失败时保留父模型。

    Args:
        row: 通过长度筛选的父模型。
        points: 该簇关联点的世界坐标，单位米。
        curves: 每条有限曲线的有序顶点序列。
        threshold: 触发分割的 F1 下限。
        min_length: 两条子线各自的最小长度，单位米。

    Returns:
        带评价记录的模型，接受分割时只保存子线的几何参数。
    """
    if not len(points):
        return dict(row, quality=dict(decision="missing_points"))
    pieces = [_sample(curve) for curve in curves]
    before = _score(points, pieces)
    report = dict(before=before, decision="keep")
    original = dict(row, quality=report)
    if before["f1"] >= threshold:
        return original
    segments = _two_lines(points, min_length)
    if not segments:
        report["decision"] = "insufficient_segments"
        return original
    children = [_sample([s["start"], s["end"]]) for s in segments]
    after = _score(points, children)
    report.update(candidate=after, decision="reject")
    # 防止高密度区域主导总分，或用两段新线丢掉原来已解释的点。
    old = cKDTree(np.vstack(pieces)).query(points)[0] <= 0.03
    new = cKDTree(np.vstack(children)).query(points)[0] <= 0.03
    if (
        after["min_support"] < 0.9
        or after["coverage"] < 0.9
        or after["f1"] < max(threshold, before["f1"] + 0.1)
        or (old.any() and new[old].mean() < 0.95)
    ):
        return original
    report["decision"] = "split"
    return dict(
        region3d=row["region3d"],
        status="split",
        segments=segments,
        quality=report,
    )
