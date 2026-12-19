"""验证多视角仿真和实际拟合共享的几何与候选选择逻辑。"""

import numpy as np

from ASL_pipeline.step06_fit import fit_assoc_ellipses as fit
from ASL_pipeline.step07_simulation import simulate_short_arcs as sim


def test_tilted_ellipse():
    """跨零参数角时，恢复的空间曲线仍应与无噪声输入重合。"""
    t = np.linspace(5, 7, 512)
    p = (
        [1, 2, 3]
        + np.outer(2 * np.cos(t), [0.6, 0, 0.8])
        + np.outer(np.sin(t), [0, 1, 0])
    )
    model, curve = fit._fit(p)
    np.testing.assert_allclose(model["radii_m"], [2, 1], atol=1e-8)
    assert (
        sim._metrics(p, np.array([2, 1]), curve, model)["hausdorff_mm"] < 1e-4
    )


def test_shared_selection():
    """平面、网格去重、多个初值和选优在同一批仿真观测上串联。"""
    truth, radii = sim._truth(2, 180, 45)
    points, views = sim._simulate(truth, sim._cameras(), 0, 0.5, 0)
    scores, _, curves = sim._compare(points, views, truth, radii)
    best = scores["multi"]["selected"]
    assert best == min(fit.METHODS, key=lambda key: scores[key]["loss_mm"])
    np.testing.assert_array_equal(curves[best], curves["multi"])
    assert scores["multi"]["final"]["hausdorff_mm"] < 10


def test_insufficient_points():
    """点数不足时四个候选都报告失败，不构造虚假弧段。"""
    best, models, _, errors = fit._candidates(np.eye(3), [])
    assert best is None and not models
    assert set(errors) == set(fit.METHODS)
