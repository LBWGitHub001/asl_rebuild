"""验证普通线段分支的方向去重、空场和 ASL 隔离。"""

import csv

import numpy as np
import pytest

from ASL_pipeline.step02_asl import straight_lines as lines


def test_coverage():
    """反向重叠应去重，垂直交叉、相隔较远的平行线均保留。"""
    base = np.array([[[0.0, 0.0], [100.0, 0.0]]])
    candidates = np.array(
        [[[100, 0], [0, 0]], [[50, -5], [50, 5]], [[0, 6], [100, 6]]]
    )
    np.testing.assert_allclose(lines._coverage(candidates, base), [1, 0, 0])
    assert not lines._coverage(candidates, base[:0]).any()


def test_empty_field(tmp_path):
    """空场导出仅含表头的 CSV，不写入已有的弧区域图。"""
    image = np.zeros((64, 64, 3), np.uint8)
    df = np.full((64, 64), 5.0, np.float32)
    region = tmp_path / "region.npy"
    region.write_bytes(b"existing")
    stats = lines.detect(image, df, df, np.empty((0, 2, 2)), tmp_path)
    assert stats["straight_count"] == 0
    assert region.read_bytes() == b"existing"
    assert (
        len((tmp_path / "straight_segments.csv").read_text().splitlines()) == 1
    )


def test_merge_sources(tmp_path, monkeypatch):
    """保留网络优先级，删除同向 ASL 重叠，记录补线来源。"""
    image = np.zeros((80, 80, 3), np.uint8)
    deep = np.array([[[5, 10], [65, 10]], [[5, 20], [65, 20]]], float)
    extra = np.array([[[60, 10], [5, 10]], [[10, 50], [60, 50]]], float)
    monkeypatch.setattr(lines, "_deep", lambda *args: deep)
    monkeypatch.setattr(lines, "_mpg", lambda *args: extra)
    stats = lines.detect(image, None, None, deep[1:], tmp_path, mpg=True)
    assert stats["mpg_added"] == 1
    with (tmp_path / "straight_segments.csv").open() as file:
        assert [r["source"] for r in csv.DictReader(file)] == ["deeplsd", "mpg"]


def test_reject_unknown_source(tmp_path):
    """版本不匹配时禁止静默套用源码修正。"""
    source = tmp_path / "mpglsd.c"
    source.write_text("other version")
    with pytest.raises(ValueError, match="版本不符"):
        lines.build_mpg(source, tmp_path)


def test_non_asl_branch_preserves_arc_state(tmp_path):
    """水平直线应由同源分支独立取出，弧结果和像素编号不变。"""
    from ASL_pipeline.step02_asl import generateEllipseCandidates as detector
    from ASL_pipeline.step02_asl.extract_asl_deeplsd import _save_non_asl

    angles = np.full((80, 128), float(detector.NOTDEF))
    angles[35:39, 8:116] = 0
    strength = np.where(angles == 0, 5.0, 0.0)
    kwargs = dict(scale=1.0, angles=angles, modgrad=strength, seeds=[(8, 35)])
    baseline = detector.LineSegmentDetection(strength, **kwargs)
    saved = []
    actual = detector.LineSegmentDetection(strength, non_asl=saved, **kwargs)
    for old, new in zip(baseline, actual, strict=True):
        np.testing.assert_array_equal(old, new)
    assert len(saved) == 1 and saved[0][1] > 0
    _save_non_asl(
        tmp_path, np.zeros((80, 128, 3), np.uint8), saved, actual[0], [], 20
    )
    labels = np.load(tmp_path / "non_asl_region.npy")
    assert np.count_nonzero(labels == 1) == len(saved[0][2])
    assert not np.any((labels > 0) & (actual[1] > 0))
