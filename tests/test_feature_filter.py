"""验证末端筛选对弧长、分段编号和缓存的处理。"""

import argparse
import json

import numpy as np

from ASL_pipeline.step06_fit import filter_features as filters


def test_visible_arc_length():
    """跨越整周边界时使用可见弧长，避免误用弦长或整圆周长。"""
    arc = dict(
        region3d=2,
        status="ok",
        interval_rad=[1.5 * np.pi, 2.5 * np.pi],
        center_m=[1, 2, 3],
        axes=[[1, 0, 0], [0, 1, 0]],
        radii_m=[0.1, 0.1],
    )
    length = filters._select([arc], False, 0.3)[0]["length_m"]
    np.testing.assert_allclose(length, 0.1 * np.pi, atol=2e-7)


def test_finite_segments_and_cache(tmp_path):
    """每段独立筛选，恰好等于阈值时保留，切换阈值不修改原文件。"""
    segments = [
        dict(start=[1, 0, 0], end=[1 + size, 0, 0]) for size in (0.04, 0.08)
    ]
    source = tmp_path / "lines.json"
    text = json.dumps(dict(lines=[dict(region3d=4, segments=segments)]))
    source.write_text(text, encoding="utf-8")
    args = argparse.Namespace(filter="length", min_length=0.08, overwrite=False)
    result = filters.filter_file(source, args, True)
    row = json.loads(result.read_text(encoding="utf-8"))["lines"][0]
    assert len(row["segments"]) == 1
    before = result.stat().st_mtime_ns
    filters.filter_file(source, args, True)
    assert before == result.stat().st_mtime_ns
    args.min_length = 0.1
    filters.filter_file(source, args, True)
    assert not json.loads(result.read_text(encoding="utf-8"))["lines"]
    assert source.read_text(encoding="utf-8") == text


def test_default_length_filter():
    """默认阈值为八厘米，关闭筛选后可直接查看原始文件。"""
    parser = argparse.ArgumentParser()
    filters.add_options(parser)
    args = parser.parse_args([])
    assert args.filter == "length"
    assert args.min_length == 0.08
    assert not hasattr(args, "min_votes")
    assert parser.parse_args(["--filter", "none"]).filter == "none"
