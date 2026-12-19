#!/usr/bin/env python3
"""簇内跨图：ASL 弧像素双向投影、量化与投票。

像素只表示「属于某条弧」，不区分是哪一条。图 A 的弧像素用该图深度抬到
世界坐标，投到图 B 后四舍五入到整数格；再用 B 格点上的实测深度抬回去，
投回 A 量化后必须仍是起点。通过的落点在 B 上累加投票。

指定 --semantic 时处理 ``clusters.json`` 里一个 ``cluster_id`` 的成员帧。
``--no-semantic`` 默认无视三维簇，用数据集全部帧的 ASL 弧像素直接互投。
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from ASL_pipeline import paths as pipeline
from ASL_pipeline.cache import (
    input_digest,
    skip_if_cached,
    stamp,
    vote_products,
    write_cache,
)
from ASL_pipeline.parallel import add_jobs, ordered_map
from ASL_pipeline.progress import track

DEFAULT_ALIGN = pipeline.GEOMETRY
DEFAULT_MATCH = pipeline.OUTPUT / "semantic"
DEFAULT_MASK_ROOT = DEFAULT_MATCH / "npy"
DEFAULT_CLUSTERS = DEFAULT_MATCH / "clusters.json"
DEFAULT_INDEX = DEFAULT_ALIGN / "index.json"
NEAR_M = 0.05
MIN_ASL_PIXELS = 100
VOTE_THRESH = 5
DEFAULT_ASL = pipeline.ASL
DEFAULT_REGION_ROOT = pipeline.ASL
DEFAULT_IMAGE_DIR = pipeline.IMAGES
DEFAULT_OUT = pipeline.VOTES
THUMB_W = 192
THUMB_H = 144
GRID_COLS = 8
# BGR：命中绿、漏投红、多投蓝。
COLOR_HIT = (0.0, 255.0, 0.0)
COLOR_MISS = (0.0, 0.0, 255.0)
COLOR_EXTRA = (255.0, 0.0, 0.0)
COLOR_ASL = (0.0, 140.0, 255.0)


def load_pose(stem: str, align_dir: Path) -> dict:
    """读 ``K,R,t`` 和图像名。

    Args:
        stem: 帧名。
        align_dir: ``output/03_geometry``。

    Returns:
        含 ``K`` ``R`` ``t`` ``image_name`` 的字典。

    Raises:
        FileNotFoundError: 第三步尚未生成对应帧。
        KeyError: 位姿文件缺少相机参数。
    """
    frame_path = align_dir / stem / "frame.json"
    if frame_path.is_file():
        payload = json.loads(frame_path.read_text(encoding="utf-8"))
        return {
            "K": np.asarray(payload["K"], dtype=np.float64),
            "R": np.asarray(payload["R"], dtype=np.float64),
            "t": np.asarray(payload["t"], dtype=np.float64),
            "image_name": payload.get("image_name", f"{stem}.jpg"),
        }
    raise FileNotFoundError(frame_path)


def camera_center(pose: dict) -> np.ndarray:
    """世界系相机光心 ``C = -R^T t``。

    Args:
        pose: 含 ``R`` ``t`` 的位姿。

    Returns:
        ``(3,)`` 光心。
    """
    return -pose["R"].T @ pose["t"]


def project_world(
    points: np.ndarray, pose: dict
) -> tuple[np.ndarray, np.ndarray]:
    """世界点投到该帧像素和相机 z。

    Args:
        points: ``(N, 3)`` 世界坐标。
        pose: 含 ``K`` ``R`` ``t``。

    Returns:
        ``uv`` 为 ``(N, 2)``，``z`` 为相机深度。
    """
    x_cam = (pose["R"] @ points.T).T + pose["t"]
    z_val = x_cam[:, 2]
    uvw = (pose["K"] @ x_cam.T).T
    uv = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-9)
    return uv, z_val


def load_cluster_record(clusters_path: Path, cluster_id: int) -> dict:
    """从 ``clusters.json`` 取出指定簇。

    Args:
        clusters_path: 簇列表 JSON。
        cluster_id: 三维语义号。

    Returns:
        该簇的完整记录。

    Raises:
        FileNotFoundError: 文件不存在。
        SystemExit: 簇号不在表里。
    """
    if not clusters_path.is_file():
        raise FileNotFoundError(f"没有 clusters.json: {clusters_path}")
    clusters = json.loads(clusters_path.read_text(encoding="utf-8"))
    found = None
    ids = []
    for cluster in clusters:
        cid = int(cluster["cluster_id"])
        ids.append(cid)
        if cid == int(cluster_id):
            found = cluster
    if found is None:
        lo, hi = (min(ids), max(ids)) if ids else (None, None)
        raise SystemExit(f"没有三维语义 {cluster_id}，合法范围 [{lo}, {hi}]")
    return found


def asl_binary_mask(
    stem: str, asl_dir: Path, region_root: Path
) -> np.ndarray | None:
    """把该帧全部 ASL 组并成一张「是弧」二值图。

    ``region.npy`` 是 1-based 线段号；组里的 ``asl_indices`` 是 0-based。
    不按 ``group_id`` 分色。

    Args:
        stem: 帧名，例如 ``frame.0045.color``。
        asl_dir: 含 ``asl_groups.json`` 的根。
        region_root: 含 ``{stem}/region.npy`` 的根。

    Returns:
        ``(H, W)`` bool；缺文件则为 ``None``。
    """
    region_path = region_root / stem / "region.npy"
    groups_path = asl_dir / stem / "asl_groups.json"
    if not region_path.is_file() or not groups_path.is_file():
        return None
    region = np.load(region_path)
    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    labels = []
    for group in groups:
        for index in group.get("asl_indices") or []:
            labels.append(int(index) + 1)
    if not labels:
        return np.zeros(region.shape, dtype=bool)
    return np.isin(region, np.unique(np.asarray(labels, dtype=region.dtype)))


def load_sam_region(
    stem: str, region_id: int, mask_root: Path
) -> np.ndarray | None:
    """读 SAM 的指定通道。

    Args:
        stem: 帧名。
        region_id: 该簇在此帧的二维区域号。
        mask_root: ``{stem}.npy`` 所在目录。

    Returns:
        bool 掩码；缺文件或通道越界则为 ``None``。
    """
    path = mask_root / f"{stem}.npy"
    if not path.is_file():
        return None
    masks = np.load(path, mmap_mode="r")
    if (
        masks.ndim != 3
        or int(region_id) < 0
        or int(region_id) >= masks.shape[0]
    ):
        return None
    return np.asarray(masks[int(region_id)], dtype=bool)


def list_all_members(index_path: Path) -> list[dict]:
    """``index.json`` 里每一帧都作为成员，不带语义区域号。

    Args:
        index_path: 数据集帧清单。

    Returns:
        ``[{stem, region_id: -1}, ...]``。

    Raises:
        FileNotFoundError: 清单不存在。
    """
    if not index_path.is_file():
        raise FileNotFoundError(f"没有 index.json: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    return [
        {"stem": str(row["stem"]), "region_id": -1}
        for row in index.get("frames") or []
    ]


def load_cluster_frames(
    cluster: dict,
    align_dir: Path,
    image_dir: Path,
    asl_dir: Path,
    region_root: Path,
    mask_root: Path,
    in_cluster: bool,
    use_semantic: bool = True,
    min_asl: int = MIN_ASL_PIXELS,
) -> tuple[list[dict], list[dict]]:
    """加载成员帧的图、位姿、深度和 ASL 掩码。

    缺图、缺深度或缺 ASL 的帧进入 ``missing``，不中断其余帧。
    ASL 像素数低于 ``min_asl`` 的帧同样跳过，避免碎弧参与互投。
    ``use_semantic`` 为假时不读 SAM。

    Args:
        cluster: 含 ``members`` 的记录。
        align_dir: ``output/03_geometry``。
        image_dir: RGB 目录。
        asl_dir: ASL 组 JSON 根。
        region_root: ``region.npy`` 根。
        mask_root: SAM npy 根。
        in_cluster: 为真时 ASL 再与该簇 SAM 区域求交。
        use_semantic: 为假则无视三维语义，不加载 SAM。
        min_asl: ASL 像素数下限，默认 100。

    Returns:
        ``(frames, missing)``。每帧含 ``stem``、``region_id``、``pose``、
        ``image``、``depth``、``asl``、``semantic``。
    """
    frames: list[dict] = []
    missing: list[dict] = []
    members = list(cluster.get("members") or [])
    for member in track(members, "加载帧", total=len(members)):
        stem = str(member["stem"])
        region_id = int(member["region_id"])
        reason = []
        try:
            pose = load_pose(stem, align_dir)
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
            missing.append(
                {"stem": stem, "region_id": region_id, "reason": str(exc)}
            )
            continue
        image_path = image_dir / pose["image_name"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            reason.append(f"无 RGB {image_path}")
        depth_path = align_dir / stem / "depth_z.npy"
        if not depth_path.is_file():
            depth = None
            reason.append(f"无深度 {depth_path}")
        else:
            depth = np.load(depth_path)
        asl = asl_binary_mask(stem, asl_dir, region_root)
        if asl is None:
            reason.append("无 region.npy 或 asl_groups.json")
        if reason:
            missing.append(
                {
                    "stem": stem,
                    "region_id": region_id,
                    "reason": "; ".join(reason),
                }
            )
            continue
        if asl.shape != depth.shape:
            missing.append(
                {
                    "stem": stem,
                    "region_id": region_id,
                    "reason": f"ASL {asl.shape} 与深度 {depth.shape} 不一致",
                }
            )
            continue
        sam = None
        if use_semantic and region_id >= 0:
            sam = load_sam_region(stem, region_id, mask_root)
            if sam is not None and sam.shape != asl.shape:
                sam = None
        if in_cluster:
            if sam is None:
                missing.append(
                    {
                        "stem": stem,
                        "region_id": region_id,
                        "reason": f"无 SAM 通道 {region_id}",
                    }
                )
                continue
            asl = asl & sam
        n_asl = int(asl.sum())
        if n_asl < int(min_asl):
            missing.append(
                {
                    "stem": stem,
                    "region_id": region_id,
                    "reason": f"ASL 像素 {n_asl} < {min_asl}",
                }
            )
            continue
        center = camera_center(pose)
        frames.append(
            {
                "stem": stem,
                "region_id": region_id,
                "pose": pose,
                "image": image,
                "image_path": image_path,
                "depth": depth,
                "asl": asl,
                "semantic": sam,
                "C": center,
            }
        )
    frames.sort(key=lambda row: row["stem"])
    return frames, missing


def lift_asl_pixels(frame: dict) -> dict:
    """把一帧 ASL 像素用该帧深度抬到世界坐标。

    Args:
        frame: ``load_cluster_frames`` 的一帧。

    Returns:
        ``u`` ``v`` 为原图像素列行，``xyz`` 为世界坐标。深度无效的像素已丢掉。
    """
    depth = frame["depth"]
    ys, xs = np.nonzero(frame["asl"])
    if xs.size == 0:
        empty = np.zeros((0,), dtype=np.int32)
        return {
            "u": empty,
            "v": empty,
            "xyz": np.zeros((0, 3), dtype=np.float64),
        }
    z_val = depth[ys, xs].astype(np.float64)
    keep = np.isfinite(z_val) & (z_val > 1e-6)
    xs = xs[keep].astype(np.int32)
    ys = ys[keep].astype(np.int32)
    z_val = z_val[keep]
    pose = frame["pose"]
    k_inv = np.linalg.inv(pose["K"])
    ones = np.ones(xs.shape[0], dtype=np.float64)
    homo = np.stack(
        (xs.astype(np.float64), ys.astype(np.float64), ones), axis=0
    )
    x_cam = (z_val * (k_inv @ homo)).T
    xyz = (x_cam - pose["t"]) @ pose["R"]
    return {"u": xs, "v": ys, "xyz": xyz}


def project_roundtrip(
    src: dict,
    dst: dict,
    src_lift: dict,
    depth_tol: float,
    atol: int,
) -> dict:
    """把源图弧像素投到目标图，再用目标深度抬回去做往返检查。

    往返必须用目标图像素上的实测深度，不能把同一个 ``x_world`` 原路投回，
    否则除量化误差外几乎总会成功。

    Args:
        src: 源帧。
        dst: 目标帧。
        src_lift: ``lift_asl_pixels(src)``。
        depth_tol: 预测 z 与目标深度允许的绝对差，米。
        atol: 往返像素切比雪夫容差，0 表示必须同一格。

    Returns:
        含源/目标整数坐标与各级布尔掩码的字典，长度与 ``src_lift`` 对齐。
    """
    n_pts = int(src_lift["u"].shape[0])
    height, width = dst["depth"].shape
    src_h, src_w = src["depth"].shape
    empty_u = np.zeros(n_pts, dtype=np.int32)
    result = {
        "u_src": src_lift["u"],
        "v_src": src_lift["v"],
        "u_dst": empty_u.copy(),
        "v_dst": empty_u.copy(),
        "projected": np.zeros(n_pts, dtype=bool),
        "depth_ok": np.zeros(n_pts, dtype=bool),
        "roundtrip": np.zeros(n_pts, dtype=bool),
    }
    if n_pts == 0:
        return result
    uv, z_pred = project_world(src_lift["xyz"], dst["pose"])
    inside = (
        (z_pred > 0.1)
        & np.isfinite(uv[:, 0])
        & np.isfinite(uv[:, 1])
        & (uv[:, 0] >= 0.0)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 0] < width - 0.5)
        & (uv[:, 1] < height - 0.5)
    )
    if not np.any(inside):
        return result
    ui = np.zeros(n_pts, dtype=np.int32)
    vi = np.zeros(n_pts, dtype=np.int32)
    ui[inside] = np.clip(np.round(uv[inside, 0]).astype(np.int32), 0, width - 1)
    vi[inside] = np.clip(
        np.round(uv[inside, 1]).astype(np.int32), 0, height - 1
    )
    result["u_dst"] = ui
    result["v_dst"] = vi
    result["projected"] = inside
    z_b = np.full(n_pts, np.nan, dtype=np.float64)
    z_b[inside] = dst["depth"][vi[inside], ui[inside]].astype(np.float64)
    depth_ok = (
        inside
        & np.isfinite(z_b)
        & (z_b > 1e-6)
        & (np.abs(z_pred - z_b) <= float(depth_tol))
    )
    result["depth_ok"] = depth_ok
    if not np.any(depth_ok):
        return result
    pose_b = dst["pose"]
    k_inv_b = np.linalg.inv(pose_b["K"])
    ones = np.ones(int(depth_ok.sum()), dtype=np.float64)
    homo_b = np.stack(
        (
            ui[depth_ok].astype(np.float64),
            vi[depth_ok].astype(np.float64),
            ones,
        ),
        axis=0,
    )
    x_cam_b = (z_b[depth_ok] * (k_inv_b @ homo_b)).T
    xyz_b = (x_cam_b - pose_b["t"]) @ pose_b["R"]
    uv_back, z_back = project_world(xyz_b, src["pose"])
    back_ok = (
        (z_back > 0.1)
        & np.isfinite(uv_back[:, 0])
        & np.isfinite(uv_back[:, 1])
        & (uv_back[:, 0] >= 0.0)
        & (uv_back[:, 1] >= 0.0)
        & (uv_back[:, 0] < src_w - 0.5)
        & (uv_back[:, 1] < src_h - 0.5)
    )
    ui_back = np.round(uv_back[:, 0]).astype(np.int32)
    vi_back = np.round(uv_back[:, 1]).astype(np.int32)
    same = (
        back_ok
        & (np.abs(ui_back - src_lift["u"][depth_ok]) <= int(atol))
        & (np.abs(vi_back - src_lift["v"][depth_ok]) <= int(atol))
    )
    roundtrip = np.zeros(n_pts, dtype=bool)
    roundtrip[depth_ok] = same
    result["roundtrip"] = roundtrip
    return result


def accumulate_votes(
    mapping: dict, asl_dst: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """把往返成功的落点累加到目标图，并分成命中/漏投/多投。

    Args:
        mapping: ``project_roundtrip`` 的返回值。
        asl_dst: 目标图 ASL 二值掩码。

    Returns:
        ``votes, hit, miss, extra``，形状与 ``asl_dst`` 相同。
    """
    height, width = asl_dst.shape
    votes = np.zeros((height, width), dtype=np.int32)
    keep = mapping["roundtrip"]
    if np.any(keep):
        np.add.at(votes, (mapping["v_dst"][keep], mapping["u_dst"][keep]), 1)
    has_vote = votes > 0
    hit = asl_dst & has_vote
    miss = asl_dst & ~has_vote
    extra = ~asl_dst & has_vote
    return votes, hit, miss, extra


def packed_pairs(
    u_a: np.ndarray,
    v_a: np.ndarray,
    u_b: np.ndarray,
    v_b: np.ndarray,
    width: int,
) -> np.ndarray:
    """把对应像素对编成 int64，便于求互惠交集。

    Args:
        u_a, v_a: 图 A 像素。
        u_b, v_b: 图 B 像素。
        width: 用于把 ``(u,v)`` 收成一行索引。两边用同一 ``width`` 只为编码，
            取两帧宽度的最大值即可。

    Returns:
        ``(N,)`` int64。
    """
    dim = int(width)
    pack_a = v_a.astype(np.int64) * dim + u_a.astype(np.int64)
    pack_b = v_b.astype(np.int64) * dim + u_b.astype(np.int64)
    span = dim * dim
    return pack_a * span + pack_b


def mutual_count(fwd: dict, rev: dict, width: int) -> int:
    """统计互惠对应：A→B 与 B→A 编码后相同的像素对个数。

    Args:
        fwd: A→B 的 ``project_roundtrip``。
        rev: B→A 的 ``project_roundtrip``。
        width: 编码宽度。

    Returns:
        互惠对数量。
    """
    keep_f = fwd["roundtrip"]
    keep_r = rev["roundtrip"]
    if not np.any(keep_f) or not np.any(keep_r):
        return 0
    keys_f = packed_pairs(
        fwd["u_src"][keep_f],
        fwd["v_src"][keep_f],
        fwd["u_dst"][keep_f],
        fwd["v_dst"][keep_f],
        width,
    )
    keys_r = packed_pairs(
        rev["u_dst"][keep_r],
        rev["v_dst"][keep_r],
        rev["u_src"][keep_r],
        rev["v_src"][keep_r],
        width,
    )
    return int(np.intersect1d(keys_f, keys_r).size)


def paint_classes(
    image: np.ndarray, hit: np.ndarray, miss: np.ndarray, extra: np.ndarray
) -> np.ndarray:
    """在目标 RGB 上画命中/漏投/多投。

    Args:
        image: BGR 原图。
        hit, miss, extra: 与图像同尺寸的布尔图。

    Returns:
        叠图副本。
    """
    canvas = image.astype(np.float32)
    for mask, color in (
        (miss, COLOR_MISS),
        (extra, COLOR_EXTRA),
        (hit, COLOR_HIT),
    ):
        if np.any(mask):
            canvas[mask] = 0.35 * canvas[mask] + 0.65 * np.asarray(color)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def paint_asl_overlay(image: np.ndarray, asl: np.ndarray) -> np.ndarray:
    """原图上标出 ASL 弧像素。

    Args:
        image: BGR。
        asl: 二值弧掩码。

    Returns:
        叠图。
    """
    canvas = image.astype(np.float32)
    if np.any(asl):
        canvas[asl] = 0.4 * canvas[asl] + 0.6 * np.asarray(COLOR_ASL)
    vis = np.clip(canvas, 0, 255).astype(np.uint8)
    cv2.putText(
        vis,
        "ASL",
        (8, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


# 黑→红→橙→黄→金。位置是归一化票数，颜色是 OpenCV BGR。
_GOLD_STOPS = np.asarray([0.0, 0.18, 0.38, 0.58, 0.78, 1.0], dtype=np.float64)
_GOLD_BGR = np.asarray(
    [
        (0, 0, 0),
        (0, 0, 160),
        (0, 32, 255),
        (0, 140, 255),
        (0, 215, 255),
        (64, 230, 255),
    ],
    dtype=np.float64,
)


def gold_lut() -> np.ndarray:
    """256 档黑金查找表。

    Returns:
        ``(256, 3)`` uint8 BGR。
    """
    xs = np.linspace(0.0, 1.0, 256)
    table = np.stack(
        [
            np.interp(xs, _GOLD_STOPS, _GOLD_BGR[:, channel])
            for channel in range(3)
        ],
        axis=1,
    )
    return np.clip(table, 0, 255).astype(np.uint8)


_GOLD_LUT = gold_lut()


def colorize_gold(level: np.ndarray) -> np.ndarray:
    """把 ``[0, 255]`` 灰度票数染成黑金热力。

    Args:
        level: uint8 灰度，0 为无票。

    Returns:
        同形状的 BGR 图。
    """
    return _GOLD_LUT[level]


def _colorbar(height: int, peak: float) -> np.ndarray:
    """竖条：顶为最大票（金），底为 0 票（黑）。

    Args:
        height: 与热力图同高。
        peak: 当前图票数最大值，只用于刻度文字。

    Returns:
        ``(H, 36, 3)`` BGR 色条。
    """
    ramp = np.linspace(255.0, 0.0, max(int(height), 1), dtype=np.float32)
    ramp = np.repeat(ramp.reshape((-1, 1)), 36, axis=1)
    bar = colorize_gold(ramp.astype(np.uint8))
    cv2.putText(
        bar,
        str(int(peak)),
        (2, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        bar,
        "0",
        (8, height - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return bar


def drop_low_votes(vote_maps: dict[str, np.ndarray], thresh: int) -> int:
    """把低于阈值的票清零，之后热力和三维都当无票。

    Args:
        vote_maps: stem 到票数图，原地修改。
        thresh: 票数下限，默认 5。

    Returns:
        被删掉的正票像素个数。
    """
    n_drop = 0
    cut = int(thresh)
    for votes in vote_maps.values():
        low = (votes > 0) & (votes < cut)
        n_drop += int(low.sum())
        votes[low] = 0
    return n_drop


def paint_vote_heatmap(votes: np.ndarray) -> np.ndarray:
    """整幅投票数热力图，与原图无关。

    0 票为黑，票数升高经红、橙、黄到金。按本图最大值归一。

    Args:
        votes: 与图像同尺寸的非负票数。

    Returns:
        右侧带 0–max 色条的热力图。
    """
    peak = float(votes.max()) if votes.size else 0.0
    scale = peak if peak > 0.0 else 1.0
    level = np.clip(votes.astype(np.float32) / scale * 255.0, 0, 255).astype(
        np.uint8
    )
    vis = colorize_gold(level)
    vis = np.hstack((vis, _colorbar(vis.shape[0], peak)))
    cv2.putText(
        vis,
        f"votes max={int(peak)}",
        (8, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


def mosaic_thumbs(thumbs: list[np.ndarray], n_cols: int) -> np.ndarray:
    """缩略图按行拼网格。

    Args:
        thumbs: 已缩放到同一尺寸的 BGR 图。
        n_cols: 列数。

    Returns:
        拼图。
    """
    if not thumbs:
        return np.zeros((THUMB_H, THUMB_W, 3), dtype=np.uint8)
    n_rows = (len(thumbs) + n_cols - 1) // n_cols
    canvas = np.zeros((n_rows * THUMB_H, n_cols * THUMB_W, 3), dtype=np.uint8)
    for index, thumb in enumerate(thumbs):
        row, col = divmod(index, n_cols)
        canvas[
            row * THUMB_H : (row + 1) * THUMB_H,
            col * THUMB_W : (col + 1) * THUMB_W,
        ] = thumb
    return canvas


def pose_payload(frame: dict) -> dict:
    """把一帧位姿收成可写 JSON 的字典。

    Args:
        frame: 成员帧。

    Returns:
        含 ``K,R,t,C`` 和区域号的字典。
    """
    pose = frame["pose"]
    return {
        "stem": frame["stem"],
        "region_id": int(frame["region_id"]),
        "image_name": pose["image_name"],
        "K": pose["K"].tolist(),
        "R": pose["R"].tolist(),
        "t": pose["t"].tolist(),
        "C": frame["C"].tolist(),
        "convention": "cam_from_world, x_cam = R @ x_world + t",
        "n_asl": int(frame["asl"].sum()),
    }


def mapping_stats(
    mapping: dict, hit: np.ndarray, miss: np.ndarray, extra: np.ndarray
) -> dict:
    """一对有向映射的计数。

    Args:
        mapping: ``project_roundtrip`` 结果。
        hit, miss, extra: 分类掩码。

    Returns:
        可写入 summary 的字典片段。
    """
    return {
        "n_src": int(mapping["u_src"].shape[0]),
        "n_projected": int(mapping["projected"].sum()),
        "n_depth_ok": int(mapping["depth_ok"].sum()),
        "n_roundtrip": int(mapping["roundtrip"].sum()),
        "n_hit": int(hit.sum()),
        "n_miss": int(miss.sum()),
        "n_extra": int(extra.sum()),
    }


def write_bundle(
    out_dir: Path,
    cluster: dict,
    frames: list[dict],
    missing: list[dict],
    pair_rows: list[dict],
    vote_maps: dict[str, np.ndarray],
    pair_vis: list[tuple[str, str, np.ndarray]],
) -> None:
    """写出数据包、投票图和叠图。

    Args:
        out_dir: ``output/04_votes/{id}``。
        cluster: 簇记录。
        frames: 成功加载的帧。
        missing: 跳过的帧。
        pair_rows: 每对映射的统计。
        vote_maps: stem 到累计投票图。
        pair_vis: ``(src, dst, 图像)`` 有向对叠图。

    Returns:
        无。副作用是写磁盘。
    """
    rgb_dir = out_dir / "rgb"
    overlay_dir = out_dir / "overlay"
    mask_dir = out_dir / "asl_mask"
    pose_dir = out_dir / "pose"
    vote_dir = out_dir / "votes"
    vis_dir = out_dir / "vis"
    vis_vote_dir = out_dir / "vis_vote"
    for path in (
        rgb_dir,
        overlay_dir,
        mask_dir,
        pose_dir,
        vote_dir,
        vis_dir,
        vis_vote_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
    thumbs = []
    frame_manifest = []
    for frame in track(frames, "写出视角", total=len(frames)):
        stem = frame["stem"]
        image = frame["image"]
        rgb_path = rgb_dir / f"{stem}.jpg"
        if frame["image_path"].is_file():
            shutil.copy2(frame["image_path"], rgb_path)
        else:
            cv2.imwrite(str(rgb_path), image)
        overlay = paint_asl_overlay(image, frame["asl"])
        cv2.putText(
            overlay,
            stem.replace(".color", ""),
            (8, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(overlay_dir / f"{stem}.jpg"), overlay)
        cv2.imwrite(
            str(mask_dir / f"{stem}.png"),
            (frame["asl"].astype(np.uint8) * 255),
        )
        (pose_dir / f"{stem}.json").write_text(
            json.dumps(pose_payload(frame), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        votes = vote_maps[stem]
        np.save(vote_dir / f"{stem}.npy", votes)
        heatmap = paint_vote_heatmap(votes)
        cv2.putText(
            heatmap,
            stem.replace(".color", ""),
            (8, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(vis_vote_dir / f"{stem}.jpg"), heatmap)
        thumb = cv2.resize(
            heatmap, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA
        )
        thumbs.append(thumb)
        frame_manifest.append(pose_payload(frame))
    cv2.imwrite(str(out_dir / "mosaic.jpg"), mosaic_thumbs(thumbs, GRID_COLS))
    for src, dst, vis in track(pair_vis, "写出成对叠图", total=len(pair_vis)):
        cv2.imwrite(str(vis_dir / f"{src}__{dst}.jpg"), vis)
    manifest = {
        "cluster_id": cluster.get("cluster_id"),
        "mode": cluster.get("mode", "semantic"),
        "min_asl": cluster.get("min_asl", MIN_ASL_PIXELS),
        "vote_thresh": cluster.get("vote_thresh", VOTE_THRESH),
        "centroid": cluster.get("centroid"),
        "n_points": cluster.get("n_points"),
        "n_members": len(cluster.get("members") or []),
        "n_loaded": len(frames),
        "missing": missing,
        "frames": frame_manifest,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps({"pairs": pair_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def select_pairs(
    frames: list[dict], pair: list[str] | None
) -> list[tuple[dict, dict]]:
    """决定要跑的有向帧对。

    Args:
        frames: 已加载帧。
        pair: ``[src, dst]``；为空则全排列。

    Returns:
        有向对列表。

    Raises:
        SystemExit: ``--pair`` 的 stem 不在已加载帧里。
    """
    by_stem = {row["stem"]: row for row in frames}
    if pair:
        src_name, dst_name = pair[0], pair[1]
        if src_name not in by_stem or dst_name not in by_stem:
            known = ", ".join(sorted(by_stem))
            raise SystemExit(f"--pair 的帧不在簇内已加载集合。已有: {known}")
        return [(by_stem[src_name], by_stem[dst_name])]
    pairs = []
    for src in frames:
        for dst in frames:
            if src["stem"] != dst["stem"]:
                pairs.append((src, dst))
    return pairs


def run_matching(
    frames: list[dict],
    pairs: list[tuple[dict, dict]],
    depth_tol: float,
    atol: int,
    write_pairs: bool = True,
    jobs: int = 1,
) -> tuple[
    list[dict], dict[str, np.ndarray], list[tuple[str, str, np.ndarray]]
]:
    """对给定有向对做映射和投票。

    先算完所有有向映射，再填互惠计数，避免一对还没反向时就求交。
    全库配对时不要把每对叠图留在内存里，否则会到数十 GB。

    Args:
        frames: 成员帧。
        pairs: 有向对。
        depth_tol: 深度门，米。
        atol: 往返像素容差。
        write_pairs: 为假则不算、不存成对叠图。
        jobs: 并行计算的最大线程数。

    Returns:
        统计行、每帧累计投票、成对叠图。
    """
    lifts = {frame["stem"]: lift_asl_pixels(frame) for frame in frames}
    vote_maps = {
        frame["stem"]: np.zeros(frame["asl"].shape, dtype=np.int32)
        for frame in frames
    }
    directed: dict[tuple[str, str], dict] = {}
    pair_stats: dict[tuple[str, str], dict] = {}
    pair_vis: list[tuple[str, str, np.ndarray]] = []
    encode_w = max(int(frame["asl"].shape[1]) for frame in frames)

    def project(pair):
        """独立计算一对帧，仅返回有效映射、统计和可选叠图。"""
        src, dst = pair
        mapping = project_roundtrip(
            src, dst, lifts[src["stem"]], depth_tol, atol
        )
        # 互惠统计只需要通过往返检查的像素，避免保存全量数组。
        valid = mapping["roundtrip"]
        compact = {
            key: mapping[key][valid]
            for key in ("u_src", "v_src", "u_dst", "v_dst")
        }
        compact["roundtrip"] = np.ones(valid.sum(), dtype=bool)
        _, hit, miss, extra = accumulate_votes(mapping, dst["asl"])
        stats = mapping_stats(mapping, hit, miss, extra)
        vis = None
        if write_pairs:
            vis = paint_classes(dst["image"], hit, miss, extra)
            cv2.putText(
                vis,
                f"{src['stem']} -> {dst['stem']}",
                (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return src["stem"], dst["stem"], compact, stats, vis

    # 单线程顺序累加，避免多个源帧同时修改同一目标票图。
    results = ordered_map(project, pairs, jobs)
    for src_id, dst_id, compact, stats, vis in track(
        results, "跨图映射", total=len(pairs)
    ):
        directed[src_id, dst_id] = compact
        pair_stats[src_id, dst_id] = stats
        np.add.at(vote_maps[dst_id], (compact["v_dst"], compact["u_dst"]), 1)
        if vis is not None:
            pair_vis.append((src_id, dst_id, vis))
    pair_rows = []
    for src, dst in pairs:
        key = (src["stem"], dst["stem"])
        rev_key = (dst["stem"], src["stem"])
        row = {
            "src": src["stem"],
            "dst": dst["stem"],
            **pair_stats[key],
            "n_mutual": 0,
        }
        if rev_key in directed:
            row["n_mutual"] = mutual_count(
                directed[key], directed[rev_key], encode_w
            )
        pair_rows.append(row)
    return pair_rows, vote_maps, pair_vis


def parse_args() -> argparse.Namespace:
    """命令行。

    Returns:
        解析后的参数。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--semantic", dest="no_semantic", action="store_false", default=True
    )
    parser.add_argument("--cluster", type=int, default=8, help="三维语义号")
    parser.add_argument(
        "--no-semantic",
        default=True,
        action="store_true",
        help="无视三维语义：用全部帧的 ASL 弧像素直接互投",
    )
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--clusters", type=Path, default=DEFAULT_CLUSTERS)
    parser.add_argument("--align-dir", type=Path, default=DEFAULT_ALIGN)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--asl-dir", type=Path, default=DEFAULT_ASL)
    parser.add_argument("--region-root", type=Path, default=DEFAULT_REGION_ROOT)
    parser.add_argument("--mask-root", type=Path, default=DEFAULT_MASK_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--in-cluster",
        action="store_true",
        help="ASL 只保留落在该簇 SAM 区域内的像素",
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        metavar=("SRC", "DST"),
        default=None,
        help="只跑这一对有向映射，例如 frame.0045.color frame.0000.color",
    )
    parser.add_argument(
        "--min-asl",
        type=int,
        default=MIN_ASL_PIXELS,
        help="ASL 区域像素数下限，少于此数的帧不参与匹配",
    )
    parser.add_argument(
        "--vote-thresh",
        type=int,
        default=VOTE_THRESH,
        help="票数低于该值的像素直接删掉，默认 5",
    )
    parser.add_argument(
        "--depth-tol", type=float, default=NEAR_M, help="深度门，米"
    )
    parser.add_argument("--atol", type=int, default=0, help="往返像素容差")
    parser.add_argument(
        "--write-pairs",
        action="store_true",
        help="写出每对叠图；全库模式默认关闭以免占满磁盘和内存",
    )
    parser.add_argument(
        "--no-write-pairs",
        action="store_true",
        help="不写成对叠图，只刷新每视角热力",
    )
    add_jobs(parser)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """按簇或全库 ASL 导出数据包并跑跨图映射投票。"""
    args = parse_args()
    if args.no_semantic:
        members = list_all_members(args.index)
        cluster = {
            "cluster_id": "all",
            "mode": "all_asl",
            "members": members,
        }
        use_semantic = False
        write_pairs = bool(args.write_pairs) and not args.no_write_pairs
        out_dir = args.out_dir / "all"
        label = "all"
    else:
        cluster = load_cluster_record(args.clusters, args.cluster)
        cluster["mode"] = "semantic"
        use_semantic = True
        write_pairs = not args.no_write_pairs
        out_dir = args.out_dir / str(int(args.cluster))
        label = f"cluster={args.cluster}"
    cluster["min_asl"] = int(args.min_asl)
    cluster["vote_thresh"] = int(args.vote_thresh)
    identity = {
        "inputs": input_digest(
            (args.align_dir, "*/frame.json"),
            (args.align_dir, "*/depth_z.npy"),
            (args.asl_dir, "*/asl_groups.json"),
            (args.region_root, "*/region.npy"),
        ),
        "stage": "4",
        "label": label,
        "index": stamp(args.index),
        "min_asl": int(args.min_asl),
        "vote_thresh": int(args.vote_thresh),
        "depth_tol": float(args.depth_tol),
        "atol": int(args.atol),
        "pair": args.pair,
        "write_pairs": write_pairs,
    }
    if use_semantic:
        identity["semantic"] = {
            "cluster": stamp(args.clusters),
            "in_cluster": args.in_cluster,
            "masks": input_digest((args.mask_root, "*.npy")),
        }
    if skip_if_cached(
        args.overwrite,
        out_dir / "cache.json",
        identity,
        vote_products(out_dir),
        f"votes {label}",
    ):
        return
    frames, missing = load_cluster_frames(
        cluster,
        args.align_dir,
        args.image_dir,
        args.asl_dir,
        args.region_root,
        args.mask_root,
        args.in_cluster and use_semantic,
        use_semantic=use_semantic,
        min_asl=args.min_asl,
    )
    if not frames:
        raise SystemExit(f"{label} 没有可加载的帧。missing={missing}")
    pairs = select_pairs(frames, args.pair)
    print(
        f"{label} frames={len(frames)} missing={len(missing)} "
        f"pairs={len(pairs)} write_pairs={write_pairs}",
        flush=True,
    )
    pair_rows, vote_maps, pair_vis = run_matching(
        frames,
        pairs,
        args.depth_tol,
        args.atol,
        write_pairs=write_pairs,
        jobs=args.jobs,
    )
    n_drop = drop_low_votes(vote_maps, args.vote_thresh)
    print(f"vote_thresh={args.vote_thresh} dropped={n_drop}", flush=True)
    write_bundle(
        out_dir, cluster, frames, missing, pair_rows, vote_maps, pair_vis
    )
    n_rt = sum(int(row["n_roundtrip"]) for row in pair_rows)
    n_src = sum(int(row["n_src"]) for row in pair_rows)
    print(f"wrote {out_dir}", flush=True)
    print(f"roundtrip={n_rt}/{n_src} pair_vis={len(pair_vis)}", flush=True)
    write_cache(out_dir / "cache.json", identity)


if __name__ == "__main__":
    main()
