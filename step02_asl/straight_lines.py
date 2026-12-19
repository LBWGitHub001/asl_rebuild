"""用已缓存的 DeepLSD 场提取普通线段，可选用 MPG-LSD 追加独有候选。"""

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from deeplsd.geometry.line_utils import filter_outlier_lines
from deeplsd.utils.tensor import preprocess_angle
from pytlsd import lsd
from scipy.spatial import cKDTree

_SOURCE_HASH = (
    "37ae7666eb76f75c8f739bb11f41bc78916dab04d87c4c2b245d2c919d12a541"
)


def build_mpg(source, directory):
    """在临时目录编译已核对版本，排除 MATLAB 入口并修复方向和的未初始化读取。

    Args:
        source: 作者的 mpglsd.c，未指定时只用 DeepLSD。
        directory: 本次运行独占的临时目录。
    Returns:
        可执行路径，或 None。源文件不会被修改。
    Raises:
        ValueError: 上游版本与本地适配器不匹配。
    """
    if source is None:
        return None
    raw = Path(source).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != _SOURCE_HASH:
        raise ValueError("mpglsd.c 版本不符，详见 docs/MPG_LSD.md")
    core = raw.split(b"void mexFunction", 1)[0]
    core = core.replace(b'#include "mpglsd.h"', b"").replace(
        b'#include "mex.h"', b""
    )
    core = core.replace(
        b"int count = 1;", b"temp_sumdx = temp_sumdy = 0.0; int count = 1;"
    )
    root = Path(directory)
    (root / "core.c").write_bytes(core)
    exe = root / "mpg"
    bridge = Path(__file__).with_name("mpg_bridge.c")
    subprocess.run(
        ["gcc", "-O2", "-I", str(root), str(bridge), "-lm", "-o", str(exe)],
        check=True,
    )
    return exe


def _mpg(gray, exe):
    """独立运行单帧核心，将 MATLAB 一基端点转换为零基 (x,y)。"""
    h, w = gray.shape
    data = f"{w} {h}\n".encode() + gray.astype(np.float64).tobytes()
    result = subprocess.run(
        [exe], input=data, stdout=subprocess.PIPE, check=True
    )
    return (
        np.frombuffer(result.stdout, np.float64)
        .reshape(-1, 7)[:, :4]
        .reshape(-1, 2, 2)
        - 1
    )


def _deep(gray, df, level):
    """复用官方 detect_afm_lines 默认设置，无需构造网络或重新推理。"""
    if gray.shape != df.shape or gray.shape != level.shape:
        raise ValueError("原图、距离场与方向场尺寸必须一致")
    norm = np.maximum(5 - df, 0).astype(np.float64)
    if not np.any(norm >= 3):
        return np.empty((0, 2, 2))
    angle = preprocess_angle(
        level.astype(np.float64) - np.pi / 2, gray, mask=True
    )[0]
    angle[norm < 3] = -1024
    lines = lsd(
        gray.astype(np.float64),
        scale=1.0,
        gradnorm=norm,
        gradangle=angle,
        grad_nfa=True,
    )[:, :4].reshape(-1, 2, 2)
    if not len(lines):
        return lines
    # 官方过滤器以 (行,列) 采样，CSV 和绘图统一保持 (x,y)。
    valid = filter_outlier_lines(
        gray,
        lines[:, :, ::-1],
        df,
        level - np.pi / 2,
        mode="inlier_thresh",
        use_grad=False,
        inlier_thresh=0.5,
        df_thresh=1.5,
        ang_thresh=np.pi / 9,
    )[0]
    return valid[:, :, ::-1]


def _length(lines):
    """计算以像素计的端点间距离。"""
    return np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)


def _coverage(lines, reference):
    """计算同向邻近覆盖率；跨越弧线的交叉点不会导致整条直线被误删。"""
    if not len(reference) or not len(lines):
        return np.zeros(len(lines))

    # 用 cos(2θ)、sin(2θ) 编码无向角，交换起终点不影响结果。
    def features(segments, counts):
        """沿线均匀采样，在位置和方向联合空间中查找相近线段。"""
        diff = segments[:, 1] - segments[:, 0]
        angle = 2 * np.arctan2(diff[:, 1], diff[:, 0])
        orient = np.column_stack((np.cos(angle), np.sin(angle))) / np.sin(
            np.deg2rad(12)
        )
        indices = np.repeat(np.arange(len(counts)), counts)
        start = np.cumsum(counts) - counts
        t = (np.arange(len(indices)) - start[indices]) / (counts[indices] - 1)
        xy = segments[indices, 0] + t[:, None] * diff[indices]
        return np.column_stack((xy, orient[indices]))

    samples = features(
        reference, np.maximum(2, np.ceil(_length(reference)).astype(int) + 1)
    )
    query = features(lines, np.full(len(lines), 48))
    dist = cKDTree(samples).query(query, distance_upper_bound=2.5)[0]
    return np.isfinite(dist).reshape(-1, 48).mean(1)


def detect(image, df, level, arc_segments, target, minimum=20.0, mpg=None):
    """写入普通线 CSV 和两张叠图，不改变任何 ASL 像素归属或组编号。

    Args:
        image: BGR 原图。
        df: 网络距离场，单位为像素。
        level: 网络方向场，单位为弧度。
        arc_segments: 保留的 ASL 组中的线段端点，形状为 N×2×2。
        target: 对应帧输出目录。
        minimum: 最小线段长度，单位为像素。
        mpg: 可选独立 MPG-LSD 进程入口。
    Returns:
        本帧各来源候选数和保留数。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    deep = _deep(gray, df, level)
    deep = deep[_length(deep) >= minimum]
    extra = _mpg(gray, mpg) if mpg else np.empty((0, 2, 2))
    extra = extra[_length(extra) >= minimum]
    stats = dict(deeplsd=len(deep), mpg=len(extra))
    # 优先保留网络候选。避免把同一边缘在两种检测器中的响应重复输出。
    extra = extra[_coverage(extra, deep) < 0.5]
    lines = np.concatenate((deep, extra))
    overlap = _coverage(lines, arc_segments)
    canvas = image.copy()
    rows = []
    for i, line in enumerate(lines):
        if overlap[i] >= 0.5:
            continue
        source = "deeplsd" if i < len(deep) else "mpg"
        rows.append(
            [
                len(rows),
                source,
                *line.ravel(),
                np.linalg.norm(line[1] - line[0]),
                overlap[i],
            ]
        )
        color = (255, 215, 36) if source == "deeplsd" else (64, 230, 85)
        cv2.line(canvas, *np.rint(line).astype(int), color, 2, cv2.LINE_AA)
    with (target / "straight_segments.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["id", "source", "x1", "y1", "x2", "y2", "length_px", "arc_overlap"]
        )
        writer.writerows(rows)
    stats.update(
        straight_count=len(rows),
        mpg_added=sum(row[1] == "mpg" for row in rows),
        min_length_px=minimum,
    )
    (target / "straight.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    for name in ("vis_straight", "vis_combined"):
        if name == "vis_combined":
            for line in arc_segments:
                cv2.line(
                    canvas,
                    *np.rint(line).astype(int),
                    (32, 115, 255),
                    2,
                    cv2.LINE_AA,
                )
        if not cv2.imwrite(str(target / f"{name}.jpg"), canvas):
            raise OSError(f"无法写入 {target}/{name}.jpg")
    return stats
