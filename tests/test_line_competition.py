"""验证普通线的深度筛选、二次去重、候选竞争和回退。"""

import numpy as np
from scipy.spatial import cKDTree

from ASL_pipeline.step06_fit import fit_assoc_lines as fit


def _sample():
    """构造距离相机两米、长度四十厘米的水平线。"""
    return np.column_stack(
        (np.linspace(0, 0.4, 101), np.zeros(101), np.full(101, 2.0))
    )


def test_depth_trim_and_frame_votes():
    """远离支撑线的离群点不能扩展端点，同一帧也不能重复投票。"""
    points = np.vstack((_sample(), [9, 0.3, 2]))
    c, d = np.array([0, 0, 2]), np.array([1, 0, 0])
    view = {"stem": "a", "xyz": points}
    assert not fit.trim_and_split_line(c, d, [view, view])
    segments = fit.trim_and_split_line(c, d, [view, dict(view, stem="b")])
    assert len(segments) == 1
    np.testing.assert_allclose(segments[0]["end"], [0.4, 0, 2])


def test_grid_and_chamfer():
    """重复深度点只计一次，延长和缩短线段都应增加双向误差。"""
    sample = _sample()
    repeated = np.vstack((sample, sample + 0.0001))
    assert len(fit._grid_sample(repeated)) == len(sample)
    tree = cKDTree(sample)

    def score(length):
        seg = dict(start=[0, 0, 2], end=[length, 0, 2], length_m=length)
        return fit._score_segments([seg], sample, tree)

    assert score(0.4) < min(score(0.2), score(0.8))


def test_refinement_rollback(monkeypatch):
    """模拟像素优化偏离真实直线，验证三维误差回退及候选选优。"""
    sample = _sample()
    views = [dict(stem=i, xyz=sample) for i in range(2)]
    d = np.array([1.0, 0, 0])
    seeds = {
        "poor": (np.array([0, 0.02, 2]), d),
        "good": (np.array([0, 0, 2]), d),
    }
    monkeypatch.setattr(
        fit,
        "optimize_support_line",
        lambda c, direction, views: (c + [0, 0.01, 0], direction),
    )
    result = fit._compete(1, sample, views, seeds)
    assert result["selected"] == "good"
    assert result["refinement"] == "kept_initial"
    np.testing.assert_allclose(result["center"], [0, 0, 2])


def test_cluster_excludes_unrelated_depth(monkeypatch):
    """把远处误匹配的孤立像素混入两帧，端点仍须落在主簇附近。"""
    sample = _sample()
    k = np.diag([500.0, 500.0, 1.0])
    frames = {}
    for stem in ("left", "right"):
        uv = np.column_stack((np.arange(101), np.zeros(101)))
        frames[stem] = dict(
            pose=dict(K=k, R=np.eye(3), t=np.zeros(3)),
            depth=np.full((1, 501), 2.0),
            uv={1: np.vstack((uv, [500, 0]))},
            segs={},
        )
    monkeypatch.setattr(fit, "_WORKER_FRAMES", frames)
    monkeypatch.setattr(fit, "_WORKER_XYZ", sample)
    monkeypatch.setattr(fit, "_WORKER_REGION", np.ones(len(sample)))
    obs = [dict(stem=stem, local_id=1) for stem in frames]
    result = fit.fit_line_cluster(("1", obs))
    assert result["sample_count"] == len(sample)
    assert result["n_views"] == 2
    assert len(result["segments"]) == 1
    np.testing.assert_allclose(result["segments"][0]["length_m"], 0.4)
