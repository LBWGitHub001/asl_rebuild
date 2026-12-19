"""验证末端优度评价、分割以及失败回退。"""

import numpy as np

from ASL_pipeline.step06_fit.fit_quality import evaluate


def test_corner_and_length_guard():
    """两条墙边解释原簇，短边未通过长度门槛时保留原模型。"""
    x = np.linspace([0, 0, 0], [1, 0, 0], 151)
    y = np.linspace([0, 0, 0], [0, 0.5, 0], 81)
    points = np.vstack((x, y))
    parent = dict(region3d=113, status="ok")
    curves = [[x[-1], y[-1]]]
    result = evaluate(parent, points, curves, 0.7, 0.08)
    assert result["status"] == "split"
    assert len(result["segments"]) == 2
    assert result["quality"]["candidate"]["f1"] > 0.98
    assert evaluate(parent, points, curves, 0.7, 0.6)["status"] == "ok"
    assert "quality" not in parent


def test_arc_and_rejected_split():
    """正确圆弧无需分割，错误模型也不能用两条短弦替代整个圆弧。"""
    t = np.linspace(0, np.pi, 401)
    points = np.column_stack((np.cos(t), np.sin(t), 0 * t))
    row = dict(region3d=1, status="ok")
    assert (
        evaluate(row, points, [points], 0.7, 0.08)["quality"]["decision"]
        == "keep"
    )
    result = evaluate(row, points, [points + 1], 0.7, 0.08)
    assert result["quality"]["decision"] == "reject"
    assert result["status"] == "ok"
