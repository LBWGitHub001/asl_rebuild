"""利用同帧 SAM2 实例掩码检查 ASL 候选组的两侧归属。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# 避开交点附近的端部，沿正负法向跨过边缘处的无标签窄带。
_POSITIONS = np.linspace(0.125, 0.875, 31)
_OFFSETS = np.array([3, 6, 12, 20, 28])
Signature = tuple[frozenset[int], frozenset[int]]


def _signature(line: np.ndarray, masks: np.ndarray) -> Signature:
    """保留至少两个偏移距离上覆盖率都达到 70% 的实例。"""
    start, end = line[:2], line[2:4]
    points = start + _POSITIONS[:, None] * (end - start)
    normal = np.array([-line[5], line[4]])
    offsets = np.concatenate((-_OFFSETS, _OFFSETS))
    xy = np.rint(points + offsets[:, None, None] * normal).astype(np.intp)
    _, height, width = masks.shape
    x, y = xy[..., 0], xy[..., 1]
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    # 只读取采样位置。越界点不计入命中，避免边界像素被重复采样。
    hits = masks[:, y.clip(0, height - 1), x.clip(0, width - 1)]
    covered = ((hits != 0) & valid).mean(axis=2) >= 0.7
    left, right = np.split(covered, 2, axis=1)
    return (
        frozenset(np.flatnonzero(left.sum(axis=1) >= 2).tolist()),
        frozenset(np.flatnonzero(right.sum(axis=1) >= 2).tolist()),
    )


def _split(group, signatures, strict):
    """在第一个冲突处切断，每个新组重新累计已知的共同实例。"""
    parts = []
    shared = None
    for index in group:
        signature = signatures[index]
        if shared is None:
            compatible = False
        elif strict:
            compatible = any(signature) and signature == shared
        else:
            # 无标签线段不能清空已有约束，也不能把互斥实例间接串起来。
            compatible = all(
                not a or not b or not a.isdisjoint(b)
                for a, b in zip(shared, signature, strict=True)
            )
        if not compatible:
            parts.append([index])
            shared = signature
        else:
            parts[-1].append(index)
            shared = tuple(
                a & b if a and b else a | b
                for a, b in zip(shared, signature, strict=True)
            )
    return parts


def split_groups(
    lines: np.ndarray,
    groups: list[list[int]],
    mask_path: Path,
    image_shape: tuple[int, int],
    mode: str = "compatible",
) -> tuple[list[list[int]], dict]:
    """在覆盖角筛选前拆分语义冲突的候选组，保持原始 ASL 编号与顺序。

    Args:
        lines: 原图尺度的线段数组，前六列为端点和单位切向。
        groups: 按切向排序的候选组，编号从零开始。
        mask_path: 当前帧的 SAM2 实例掩码文件。
        image_shape: 原图高度和宽度。
        mode: compatible 禁止已知冲突，strict 要求两侧签名完全一致且
            至少一侧有标签，off 仅使用几何分组。

    Returns:
        拆分后的组与逐帧诊断信息。仅读取掩码，不修改线段或输入分组。

    Raises:
        ValueError: 模式未知，或掩码通道布局、分辨率不符。
        FileNotFoundError: 严格模式缺少本帧掩码文件。
    """
    if mode not in ("compatible", "strict", "off"):
        raise ValueError(f"未知语义分组模式 {mode}")
    report = {"mode": mode, "mask": str(mask_path), "cuts": []}
    if mode == "off":
        return groups, dict(report, status="disabled")
    if not mask_path.is_file():
        if mode == "strict":
            raise FileNotFoundError(mask_path)
        return groups, dict(report, status="missing")
    masks = np.load(mask_path, mmap_mode="r")
    if masks.ndim != 3 or masks.shape[1:] != image_shape:
        raise ValueError(
            f"{mask_path} 需要 (N, {image_shape})，实际为 {masks.shape}"
        )
    result = []
    for group in groups:
        if len(group) < 2:
            result.append(group)
            continue
        signatures = {i: _signature(lines[i], masks) for i in group}
        parts = _split(group, signatures, mode == "strict")
        result.extend(parts)
        if len(parts) > 1:
            report["cuts"].append(
                {
                    "before": group,
                    "after": parts,
                    "sides": [
                        [sorted(side) for side in signatures[i]] for i in group
                    ],
                }
            )
    return result, dict(report, status="checked")
