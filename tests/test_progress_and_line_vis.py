"""验证进度条遍历和直线三维可视化几何。"""

import io
from contextlib import redirect_stderr

import numpy as np

from ASL_pipeline.progress import track
from ASL_pipeline.step06_fit.fit_assoc_lines import (
    fitted_line_set,
    index_line_pixels,
    line_geometries,
    line_observation_uv,
)


def test_track_preserves_order_and_writes_bar():
    """进度条应按原顺序产出元素，并在 stderr 写出计数。"""
    buffer = io.StringIO()
    with redirect_stderr(buffer):
        seen = list(track(["a", "b", "c"], "demo", total=3))
    assert seen == ["a", "b", "c"]
    text = buffer.getvalue()
    assert "demo" in text
    assert "3/3" in text


def test_line_observation_uv_uses_region_and_votes(tmp_path):
    """只有区域号匹配且票数大于 0 的像素进入观测。"""
    stem = "frame.0000.color"
    asl_dir = tmp_path / "asl"
    vote_dir = tmp_path / "votes"
    (asl_dir / stem).mkdir(parents=True)
    vote_dir.mkdir()
    region = np.zeros((4, 5), np.int32)
    region[1, 2] = 7
    region[2, 3] = 7
    region[3, 1] = 8
    votes = np.zeros((4, 5), np.int32)
    votes[1, 2] = 6
    votes[2, 3] = 0
    votes[3, 1] = 9
    np.save(asl_dir / stem / "non_asl_region.npy", region)
    np.save(vote_dir / f"{stem}.npy", votes)
    uv = line_observation_uv(stem, 7, asl_dir, vote_dir)
    np.testing.assert_array_equal(uv, [[2.0, 1.0]])
    table = index_line_pixels(region, votes)
    np.testing.assert_array_equal(table[7], [[2.0, 1.0]])
    np.testing.assert_array_equal(table[8], [[1.0, 3.0]])


def test_line_geometries_keep_segment_endpoints():
    """拟合线段应按簇写入 LineSet，端点与输入一致。"""
    xyz = np.array(
        [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.2, 1.0]],
        dtype=np.float64,
    )
    region = np.array([0, 0, 1], dtype=np.int32)
    results = [
        {
            "region3d": 0,
            "segments": [
                {"start": [0.0, 0.0, 1.0], "end": [0.1, 0.0, 1.0]},
            ],
        }
    ]
    cloud, line_set = line_geometries(xyz, region, results)
    assert np.asarray(cloud.points).shape == (3, 3)
    points = np.asarray(line_set.points)
    edges = np.asarray(line_set.lines)
    assert edges.shape == (1, 2)
    np.testing.assert_allclose(points[edges[0, 0]], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(points[edges[0, 1]], [0.1, 0.0, 1.0])
    only_lines = fitted_line_set(results)
    assert np.asarray(only_lines.lines).shape == (1, 2)
