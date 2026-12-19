"""验证二维语义约束、未知掩码、重叠实例和覆盖角重算。"""

import numpy as np
import pytest

from ASL_pipeline.step02_asl.generateEllipseCandidates import calcuGroupCoverage
from ASL_pipeline.step02_asl.semantic_groups import split_groups


def _scene(tmp_path, overlap=False):
    """构造两侧有不同实例、中间段无标签的水平边缘。"""
    masks = np.zeros((3, 80, 120), dtype=bool)
    masks[0, :40, :40] = True
    masks[1, :40, 80:] = True
    if overlap:
        masks[2, :40, :] = True
    path = tmp_path / "masks.npy"
    np.save(path, masks)
    lines = np.array(
        [[x, 40, x + 30, 40, 1, 0, 30, 1] for x in (5, 45, 85)], dtype=float
    )
    return lines, path


def test_unknown_cannot_bridge_conflict(tmp_path):
    """中间未知段不能让两端无共同实例的线段留在同一组。"""
    lines, path = _scene(tmp_path)
    original = [[0, 1, 2]]
    groups, report = split_groups(lines, original, path, (80, 120))
    assert groups == [[0, 1], [2]]
    assert original == [[0, 1, 2]]
    assert report["cuts"][0]["sides"] == [[[0], []], [[], []], [[1], []]]
    strict, _ = split_groups(lines, original, path, (80, 120), "strict")
    assert strict == [[0], [1], [2]]


def test_nested_masks_and_strict_mode(tmp_path):
    """默认模式允许共享外层掩码，严格模式要求完整签名相同。"""
    lines, path = _scene(tmp_path, overlap=True)
    groups = [[0, 2]]
    assert split_groups(lines, groups, path, (80, 120))[0] == groups
    assert split_groups(lines, groups, path, (80, 120), "strict")[0] == [
        [0],
        [2],
    ]


def test_corner_and_coverage(tmp_path):
    """检查冲突切断后按新首尾方向重算覆盖角，单段覆盖角为零。"""
    lines, path = _scene(tmp_path)
    lines[2, 4:6] = [np.cos(0.1), -np.sin(0.1)]
    before = [[0, 2]]
    assert calcuGroupCoverage(lines, before)[0] > np.deg2rad(1)
    after, _ = split_groups(lines, before, path, (80, 120))
    assert after == [[0], [2]]
    np.testing.assert_array_equal(calcuGroupCoverage(lines, after), [0, 0])
    assert split_groups(lines, before, path, (80, 120), "off")[0] == before


def test_missing_or_misaligned_masks(tmp_path):
    """默认缺图回退，严格模式报错，尺寸错误不能静默使用。"""
    lines, path = _scene(tmp_path)
    missing = tmp_path / "missing.npy"
    groups = [[0, 2]]
    assert split_groups(lines, groups, missing, (80, 120))[0] == groups
    with pytest.raises(FileNotFoundError):
        split_groups(lines, groups, missing, (80, 120), "strict")
    with pytest.raises(ValueError):
        split_groups(lines, groups, path, (120, 80))
