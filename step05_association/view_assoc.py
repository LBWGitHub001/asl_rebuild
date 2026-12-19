#!/usr/bin/env python3
"""用 Open3D 查看增量关联得到的三维点云簇。

默认读 ``05_association/clusters.npz``，按 ``region3d`` 分色。点是
抬到世界系的真实坐标（每体素取原始点均值），不是格子中心。颜色与
``vis_cluster`` 叠图同一套 HSV。有显示器则弹窗，并写出 ``clusters.ply``。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from ASL_pipeline import paths as pipeline
from ASL_pipeline.cache import input_digest, skip_if_cached, write_cache
from ASL_pipeline.camera_view import frustum_from_pose
from ASL_pipeline.progress import track
from ASL_pipeline.step04_votes.match_arc_pixels import (
    DEFAULT_ALIGN,
    load_pose,
)

DEFAULT_CAM_SCALE = 0.12


def can_open_window() -> bool:
    """当前环境是否像能弹出 Open3D 窗口。

    Returns:
        有显示器则为真。
    """
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def cluster_colors(region3d: np.ndarray) -> np.ndarray:
    """按三维簇号生成 RGB，色相沿簇号均分。

    Args:
        region3d: ``(N,)`` 簇号。

    Returns:
        ``(N, 3)`` RGB，值域 ``[0, 1]``。
    """
    ids = np.asarray(region3d, dtype=np.int32)
    if ids.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    n_cluster = max(int(ids.max()) + 1, 1)
    hue = (180.0 * (ids.astype(np.float64) + 0.5) / n_cluster) % 180.0
    hsv = (
        np.stack(
            (hue, np.full(ids.shape[0], 220.0), np.full(ids.shape[0], 255.0)),
            axis=1,
        )
        .astype(np.uint8)
        .reshape(-1, 1, 3)
    )
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(-1, 3)
    return bgr[:, ::-1].astype(np.float64) / 255.0


def load_assoc_cloud(export_dir: Path) -> tuple[o3d.geometry.PointCloud, dict]:
    """从 ``clusters.npz`` 建点云，并读冲突摘要。

    Args:
        export_dir: ``05_association``。

    Returns:
        点云与统计字典。

    Raises:
        FileNotFoundError: 没有 ``clusters.npz``。
    """
    npz_path = export_dir / "clusters.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"没有 {npz_path}，先跑 python ASL_pipeline/run.py 5"
        )
    payload = np.load(npz_path)
    xyz = np.asarray(payload["xyz"], dtype=np.float64)
    region = np.asarray(payload["region3d"], dtype=np.int32)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.colors = o3d.utility.Vector3dVector(cluster_colors(region))
    n_id = int(np.unique(region).size) if region.size else 0
    stats = {
        "n_points": int(xyz.shape[0]),
        "n_region": n_id,
        "region_min": int(region.min()) if region.size else -1,
        "region_max": int(region.max()) if region.size else -1,
        "n_conflicts": 0,
        "n_lookup": 0,
    }
    conflict_path = export_dir / "conflicts.json"
    if conflict_path.is_file():
        info = json.loads(conflict_path.read_text(encoding="utf-8"))
        stats["n_conflicts"] = int(info.get("n_conflicts") or 0)
        stats["n_lookup"] = int(info.get("n_lookup") or 0)
        stats["n_clusters_json"] = int(info.get("n_clusters") or n_id)
    return cloud, stats


def poses_from_lookup(export_dir: Path, align_dir: Path) -> list[dict]:
    """双向表里出现过的帧位姿，用来画相机锥体。

    Args:
        export_dir: 含 ``lookup.json``。
        align_dir: ``output/03_geometry``。

    Returns:
        ``load_pose`` 字典列表。缺文件则为空。
    """
    lookup_path = export_dir / "lookup.json"
    if not lookup_path.is_file():
        return []
    lookup = json.loads(lookup_path.read_text(encoding="utf-8"))
    stems = sorted(
        {str(key).split("|", 1)[0] for key in (lookup.get("to_3d") or {})}
    )
    poses = []
    for stem in track(stems, "加载相机", total=len(stems)):
        poses.append(load_pose(stem, align_dir))
    return poses


def parse_args() -> argparse.Namespace:
    """命令行。

    Returns:
        解析后的参数。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="含 clusters.npz 的目录，默认 05_association",
    )
    parser.add_argument(
        "--lines",
        action="store_true",
        help="读取直线关联目录 05_association/lines",
    )
    parser.add_argument("--align-dir", type=Path, default=DEFAULT_ALIGN)
    parser.add_argument(
        "--cameras",
        action="store_true",
        help="同时画 lookup 里出现过的相机锥体",
    )
    parser.add_argument("--cam-scale", type=float, default=DEFAULT_CAM_SCALE)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument(
        "--ply",
        type=Path,
        default=None,
        help="点云输出路径，默认写在导出目录 clusters.ply",
    )
    return parser.parse_args()


def main() -> None:
    """加载关联点云，写 ply，有显示器则弹出窗口。"""
    args = parse_args()
    if args.export_dir is not None:
        export_dir = args.export_dir
    elif args.lines:
        export_dir = pipeline.ASSOCIATION / "lines"
    else:
        export_dir = pipeline.ASSOCIATION
    ply_path = args.ply if args.ply is not None else export_dir / "clusters.ply"
    cache = ply_path.with_suffix(".assoc.cache.json")
    identity = {
        "inputs": input_digest(
            (export_dir, "clusters.npz"),
            (export_dir, "lookup.json"),
            (export_dir, "conflicts.json"),
        )
    }
    if skip_if_cached(
        args.overwrite or not cache.is_file(),
        cache,
        identity,
        [ply_path],
        "clusters",
    ):
        if args.no_window or not can_open_window():
            return
        cloud = o3d.io.read_point_cloud(str(ply_path))
    else:
        cloud, stats = load_assoc_cloud(export_dir)
        if not o3d.io.write_point_cloud(str(ply_path), cloud):
            raise OSError(f"无法写入 {ply_path}")
        print(
            f"points={stats['n_points']} regions={stats['n_region']} "
            f"ids=[{stats['region_min']},{stats['region_max']}] "
            f"lookup={stats['n_lookup']} conflicts={stats['n_conflicts']} "
            f"ply={ply_path}",
            flush=True,
        )
        write_cache(cache, identity)
    if args.no_window or not can_open_window():
        if not args.no_window:
            print("没有显示器，只写出 ply", flush=True)
        return
    geometries: list[o3d.geometry.Geometry] = [cloud]
    if not args.lines:
        line_dir = pipeline.ASSOCIATION / "lines"
        if (line_dir / "clusters.npz").is_file():
            line_cloud, _ = load_assoc_cloud(line_dir)
            geometries.append(line_cloud)
        line_json = pipeline.FIT / "lines.json"
        if line_json.is_file():
            from ASL_pipeline.step06_fit.fit_assoc_lines import (
                load_fitted_line_set,
            )

            fitted = load_fitted_line_set(line_json)
            if fitted.has_lines():
                geometries.append(fitted)
    if args.cameras:
        cameras = o3d.geometry.LineSet()
        for pose in poses_from_lookup(export_dir, args.align_dir):
            cameras += frustum_from_pose(pose, args.cam_scale)
        geometries.append(cameras)
    vis = o3d.visualization.Visualizer()
    title = "line assoc region3d" if args.lines else "assoc region3d"
    vis.create_window(window_name=title, width=1280, height=800)
    for geom in geometries:
        vis.add_geometry(geom)
    opt = vis.get_render_option()
    opt.background_color = np.asarray((0.04, 0.04, 0.05))
    opt.point_size = 4.0
    opt.line_width = 3.0
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
