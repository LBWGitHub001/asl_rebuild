"""方案 A（普通直线三维重建）核心几何与关联单元测试。"""

import numpy as np

from ASL_pipeline.step05_association.assoc_line_pixels import line_pair_compatible
from ASL_pipeline.step06_fit.fit_assoc_lines import (
    ray_line_closest_params,
    solve_support_line_from_planes,
    trim_and_split_line,
)


def test_line_pair_compatible_filters_angle_and_offset():
    t = np.linspace(0.0, 1.0, 50)
    pts_a = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    # 共线且无偏移
    pts_b_ok = np.column_stack([t + 0.5, np.zeros_like(t) + 0.005, np.zeros_like(t)])
    assert line_pair_compatible(pts_a, pts_b_ok)

    # 方向相同但平行错开 30 mm (> 15 mm)
    pts_b_offset = np.column_stack([t, np.full_like(t, 0.03), np.zeros_like(t)])
    assert not line_pair_compatible(pts_a, pts_b_offset)

    # 夹角 20 度 (> 8 度)
    ang = np.radians(20.0)
    pts_b_rot = np.column_stack([t * np.cos(ang), t * np.sin(ang), np.zeros_like(t)])
    assert not line_pair_compatible(pts_a, pts_b_rot)


def test_solve_support_line_from_planes():
    # 真值直线: X(t) = (0, 1, 2) + t*(1, 0, 0)
    # 两个正交平面: y = 1 -> (0, 1, 0, -1); z = 2 -> (0, 0, 1, -2)
    planes = np.array(
        [
            [0.0, 1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, -2.0],
            [0.0, 1.0 / np.sqrt(2), 1.0 / np.sqrt(2), -3.0 / np.sqrt(2)],
        ],
        dtype=np.float64,
    )
    c, d, cond = solve_support_line_from_planes(planes)
    assert cond > 0.1
    assert abs(abs(np.dot(d, [1.0, 0.0, 0.0])) - 1.0) < 1e-6
    assert np.allclose(c, [0.0, 1.0, 2.0], atol=1e-6)


def test_ray_line_closest_and_trim_split():
    c = np.array([0.0, 0.0, 2.0])
    d = np.array([1.0, 0.0, 0.0])
    k_mat = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])

    # 构造两个相机视角，观测 [0.0, 0.2] 和 [0.6, 0.8] 两段（中间 0.4m 空缺）
    views = []
    for tx in (-0.3, 0.3):
        r_mat = np.eye(3)
        t_vec = np.array([-tx, 0.0, 0.0])
        origin = -r_mat.T @ t_vec
        xs = np.concatenate([np.linspace(0.0, 0.2, 15), np.linspace(0.6, 0.8, 15)])
        pts3d = np.column_stack([xs, np.zeros_like(xs), np.full_like(xs, 2.0)])
        cam = (r_mat @ pts3d.T).T + t_vec
        hom = (k_mat @ cam.T).T
        uv = hom[:, :2] / hom[:, 2:3]
        views.append({"K": k_mat, "R": r_mat, "t": t_vec, "origin": origin, "uv": uv})

    segments = trim_and_split_line(c, d, views, bin_size=0.04, min_views=2, max_gap_bins=2)
    assert len(segments) == 2
    assert segments[0]["t_start"] < 0.05 and segments[0]["t_end"] > 0.15
    assert segments[1]["t_start"] < 0.65 and segments[1]["t_end"] > 0.75

    # 验证 ray_line_closest_params 对正交射线的解析解
    rays = np.array([[0.0, 0.0, 1.0]])
    t_star, lam_star, valid = ray_line_closest_params(c, d, np.zeros(3), rays)
    assert valid[0]
    assert np.isclose(t_star[0], 0.0)
    assert np.isclose(lam_star[0], 2.0)
