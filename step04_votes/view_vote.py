#!/usr/bin/env python3
"""用 Open3D 查看投票在三维里的结构。

读 ``04_votes`` 里每帧的票数图，把票数大于 0 的像素用该帧深度抬到
世界坐标。颜色按票数从蓝经红到金；无票像素不画。多帧落到同一体素时保留
票数更高的点。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from ASL_pipeline.cache import input_digest, skip_if_cached, write_cache
from ASL_pipeline.camera_view import frustum_from_pose
from ASL_pipeline.progress import track
from ASL_pipeline.step04_votes.match_arc_pixels import (
    DEFAULT_ALIGN,
    DEFAULT_OUT,
    load_pose,
)

DEFAULT_VOXEL_M = 0.008
DEFAULT_CAM_SCALE = 0.12
# 归一化票数 → RGB：蓝 → 红 → 橙 → 金。
_VOTE_STOPS = np.asarray([0.0, 0.35, 0.65, 1.0], dtype=np.float64)
_VOTE_RGB = np.asarray(
    [
        (0.12, 0.32, 1.00),
        (1.00, 0.10, 0.08),
        (1.00, 0.55, 0.04),
        (1.00, 0.88, 0.28),
    ],
    dtype=np.float64,
)


def can_open_window() -> bool:
    """当前环境是否像能弹出 Open3D 窗口。

    Returns:
        有显示器则为真。
    """
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def vote_color(values: np.ndarray, peak: float) -> np.ndarray:
    """按票数插值蓝–红–金。

    Args:
        values: ``(N,)`` 正票数。
        peak: 用来归一的最大值。

    Returns:
        ``(N, 3)`` RGB，值域 ``[0, 1]``。
    """
    scale = float(peak) if peak > 0.0 else 1.0
    t = np.clip(values.astype(np.float64) / scale, 0.0, 1.0)
    channels = [
        np.interp(t, _VOTE_STOPS, _VOTE_RGB[:, axis]) for axis in range(3)
    ]
    return np.clip(np.stack(channels, axis=1), 0.0, 1.0)


def lift_voted_pixels(
    votes: np.ndarray, depth: np.ndarray, pose: dict
) -> tuple[np.ndarray, np.ndarray]:
    """把本帧票数大于 0、且深度有效的像素抬到世界坐标。

    Args:
        votes: ``(H, W)`` 票数。
        depth: 同尺寸针孔 z。
        pose: ``K, R, t``。

    Returns:
        ``xyz`` ``(N, 3)`` 与 ``vals`` ``(N,)`` 票数。没有点时 N=0。
    """
    if votes.shape != depth.shape:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(
            (0,), dtype=np.float64
        )
    ys, xs = np.nonzero(votes > 0)
    if xs.size == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(
            (0,), dtype=np.float64
        )
    z_val = depth[ys, xs].astype(np.float64)
    keep = np.isfinite(z_val) & (z_val > 1e-6)
    xs = xs[keep]
    ys = ys[keep]
    z_val = z_val[keep]
    vals = votes[ys, xs].astype(np.float64)
    if xs.size == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(
            (0,), dtype=np.float64
        )
    k_inv = np.linalg.inv(np.asarray(pose["K"], dtype=np.float64))
    ones = np.ones(xs.shape[0], dtype=np.float64)
    homo = np.stack(
        (xs.astype(np.float64), ys.astype(np.float64), ones), axis=0
    )
    x_cam = (z_val * (k_inv @ homo)).T
    rotation = np.asarray(pose["R"], dtype=np.float64)
    translation = np.asarray(pose["t"], dtype=np.float64)
    xyz = (x_cam - translation) @ rotation
    return xyz, vals


def voxel_keep_max(
    points: np.ndarray, votes: np.ndarray, voxel_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """同一体素只留票数最高的点，避免多视角重叠糊成一团。

    Args:
        points: ``(N, 3)``。
        votes: ``(N,)``。
        voxel_m: 体素边长，米；``<=0`` 则原样返回。

    Returns:
        下采样后的点和票数。
    """
    if voxel_m <= 0.0 or points.shape[0] == 0:
        return points, votes
    origin = points.min(axis=0)
    ijk = np.floor((points - origin) / float(voxel_m)).astype(np.int64)
    ijk -= ijk.min(axis=0)
    nx = int(ijk[:, 0].max()) + 1
    ny = int(ijk[:, 1].max()) + 1
    flat = ijk[:, 0] + ijk[:, 1] * nx + ijk[:, 2] * (nx * ny)
    # 主键体素、次键票数从高到低，每组取第一个。
    order = np.lexsort((-votes, flat))
    flat_s = flat[order]
    first = np.ones(flat_s.shape[0], dtype=bool)
    first[1:] = flat_s[1:] != flat_s[:-1]
    keep = order[first]
    return points[keep], votes[keep]


def save_vote_histogram(votes: np.ndarray, stats: dict, out_path: Path) -> Path:
    """画出点云票数直方图，柱色与三维点一致。

    横轴是票数，纵轴是该票数的点数。标题写点云总点数。图例标明蓝/红/金
    对应的票数。

    Args:
        votes: 点云里每个点的票数，已去掉 0 票。
        stats: ``load_vote_cloud`` 的统计，需含 ``n_kept`` ``n_raw``
            ``vote_min`` ``vote_max``。
        out_path: PNG 路径。

    Returns:
        写出的路径。
    """
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    peak = float(stats["vote_max"])
    lo = int(np.floor(votes.min()))
    hi = int(np.ceil(votes.max()))
    edges = np.arange(lo, hi + 2, dtype=np.int32)
    counts, _ = np.histogram(votes, bins=edges)
    centers = edges[:-1].astype(np.float64)
    colors = vote_color(centers, peak)
    fig, axis = plt.subplots(figsize=(11.5, 5.2))
    axis.bar(
        centers,
        counts,
        width=0.85,
        color=colors,
        edgecolor="black",
        linewidth=0.4,
        zorder=3,
    )
    y_max = float(counts.max()) if counts.size else 1.0
    for vote, count, rgb in zip(centers, counts, colors, strict=False):
        if int(count) <= 0:
            continue
        axis.text(
            vote,
            count + 0.012 * y_max,
            str(int(count)),
            ha="center",
            va="bottom",
            fontsize=8,
            color=rgb,
        )
    axis.set_xlabel("票数（柱色 = 点云颜色）")
    axis.set_ylabel("点云点数")
    axis.set_title(
        f"投票点云直方图    点数 {int(stats['n_kept'])}    "
        f"体素前 {int(stats['n_raw'])}    "
        f"票数 {int(stats['vote_min'])}–{int(stats['vote_max'])}"
    )
    axis.set_xticks(centers)
    axis.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6, zorder=0)
    legend_votes = np.asarray(
        [
            stats["vote_min"],
            0.35 * peak,
            0.65 * peak,
            peak,
        ],
        dtype=np.float64,
    )
    legend_colors = vote_color(legend_votes, peak)
    labels = [
        f"蓝  {legend_votes[0]:.0f} 票",
        f"红  {legend_votes[1]:.0f} 票",
        f"橙  {legend_votes[2]:.0f} 票",
        f"金  {legend_votes[3]:.0f} 票",
    ]
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=rgb, edgecolor="black")
        for rgb in legend_colors
    ]
    axis.legend(
        handles, labels, loc="upper right", framealpha=0.92, title="配色"
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def load_vote_cloud(
    export_dir: Path, align_dir: Path, voxel_m: float
) -> tuple[o3d.geometry.PointCloud, dict, list[dict], np.ndarray]:
    """把导出目录里所有票数图抬成一朵点云。

    Args:
        export_dir: 含 ``votes/*.npy`` 的簇导出目录。
        align_dir: ``output/03_geometry``，用来读深度和位姿。
        voxel_m: 体素边长。

    Returns:
        点云、统计、成功抬点的帧位姿，以及每个点的票数。

    Raises:
        FileNotFoundError: 没有票数图。
        ValueError: 有票数图但抬不出任何点。
    """
    vote_dir = export_dir / "votes"
    paths = sorted(vote_dir.glob("*.npy"))
    if not paths:
        raise FileNotFoundError(f"没有 votes/*.npy: {vote_dir}")
    chunks: list[np.ndarray] = []
    vals_chunks: list[np.ndarray] = []
    poses: list[dict] = []
    n_skip = 0
    for path in track(paths, "抬投票点", total=len(paths)):
        stem = path.stem
        votes = np.load(path)
        depth_path = align_dir / stem / "depth_z.npy"
        if not depth_path.is_file():
            n_skip += 1
            continue
        pose = load_pose(stem, align_dir)
        depth = np.load(depth_path)
        xyz, vals = lift_voted_pixels(votes, depth, pose)
        if xyz.shape[0] == 0:
            n_skip += 1
            continue
        chunks.append(xyz)
        vals_chunks.append(vals)
        poses.append(
            {
                "stem": stem,
                "K": pose["K"],
                "R": pose["R"],
                "t": pose["t"],
            }
        )
    if not chunks:
        raise ValueError(f"票数图都抬不出点: {vote_dir}")
    points = np.vstack(chunks)
    votes = np.concatenate(vals_chunks)
    n_raw = int(points.shape[0])
    points, votes = voxel_keep_max(points, votes, voxel_m)
    peak = float(votes.max()) if votes.size else 0.0
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(vote_color(votes, peak))
    stats = {
        "frames": len(poses),
        "skipped": n_skip,
        "n_raw": n_raw,
        "n_kept": int(points.shape[0]),
        "vote_min": float(votes.min()) if votes.size else 0.0,
        "vote_max": peak,
        "voxel_m": float(voxel_m),
    }
    return cloud, stats, poses, votes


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
        help="读全库 ASL 投票，对应 04_votes/all",
    )
    parser.add_argument("--export-dir", type=Path, default=None)
    parser.add_argument(
        "--lines",
        action="store_true",
        help="读取直线投票目录 04_votes/lines",
    )
    parser.add_argument("--align-dir", type=Path, default=DEFAULT_ALIGN)
    parser.add_argument(
        "--voxel",
        type=float,
        default=DEFAULT_VOXEL_M,
        help="体素边长米，0 表示不下采样",
    )
    parser.add_argument(
        "--cameras",
        action="store_true",
        help="同时画参与抬点的相机锥体",
    )
    parser.add_argument("--cam-scale", type=float, default=DEFAULT_CAM_SCALE)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument(
        "--ply",
        type=Path,
        default=None,
        help="点云输出路径，默认写在导出目录 vote_cloud.ply",
    )
    parser.add_argument(
        "--hist",
        type=Path,
        default=None,
        help="直方图 PNG，默认写在导出目录 vote_hist.png",
    )
    return parser.parse_args()


def main() -> None:
    """加载投票点云，写 ply 和直方图，有显示器则弹出窗口。"""
    args = parse_args()
    if args.export_dir is not None:
        export_dir = args.export_dir
    elif args.lines:
        export_dir = DEFAULT_OUT / "lines"
    elif args.no_semantic:
        export_dir = DEFAULT_OUT / "all"
    else:
        export_dir = DEFAULT_OUT / str(int(args.cluster))
    ply_path = (
        args.ply if args.ply is not None else export_dir / "vote_cloud.ply"
    )
    hist_path = (
        args.hist if args.hist is not None else export_dir / "vote_hist.png"
    )
    cache = ply_path.with_suffix(".vote.cache.json")
    identity = {
        "voxel": args.voxel,
        "hist": str(hist_path),
        "inputs": input_digest(
            (export_dir / "votes", "*.npy"),
            (args.align_dir, "*/depth_z.npy"),
            (args.align_dir, "*/frame.json"),
        ),
    }
    if skip_if_cached(
        args.overwrite or not cache.is_file(),
        cache,
        identity,
        [ply_path, hist_path],
        "vote cloud",
    ):
        if args.no_window or not can_open_window():
            return
        cloud = o3d.io.read_point_cloud(str(ply_path))
        poses = []
        if args.cameras:
            poses = [
                load_pose(path.stem, args.align_dir)
                for path in sorted((export_dir / "votes").glob("*.npy"))
                if (args.align_dir / path.stem / "depth_z.npy").is_file()
            ]
    else:
        cloud, stats, poses, votes = load_vote_cloud(
            export_dir, args.align_dir, args.voxel
        )
        if not o3d.io.write_point_cloud(str(ply_path), cloud):
            raise OSError(f"无法写入 {ply_path}")
        save_vote_histogram(votes, stats, hist_path)
        print(
            f"frames={stats['frames']} skipped={stats['skipped']} "
            f"raw={stats['n_raw']} kept={stats['n_kept']} "
            f"votes=[{stats['vote_min']:.0f},{stats['vote_max']:.0f}] "
            f"ply={ply_path} hist={hist_path}",
            flush=True,
        )
        unique, counts = np.unique(
            np.rint(votes).astype(np.int32), return_counts=True
        )
        peak = float(stats["vote_max"])
        print("票数  点数  RGB", flush=True)
        for vote, count in zip(unique.tolist(), counts.tolist(), strict=False):
            rgb = vote_color(np.asarray([vote], dtype=np.float64), peak)[0]
            print(
                f"{vote:4d}  {count:6d}  "
                f"({rgb[0]:.2f},{rgb[1]:.2f},{rgb[2]:.2f})",
                flush=True,
            )
        write_cache(cache, identity)
    if args.no_window or not can_open_window():
        if not args.no_window:
            print("没有显示器，只写出 ply", flush=True)
        return
    geometries: list[o3d.geometry.Geometry] = [cloud]
    if args.cameras:
        cameras = o3d.geometry.LineSet()
        for pose in poses:
            cameras += frustum_from_pose(pose, args.cam_scale)
        geometries.append(cameras)
    vis = o3d.visualization.Visualizer()
    title = "line vote cloud" if args.lines else "vote cloud"
    vis.create_window(window_name=title, width=1280, height=800)
    for geom in geometries:
        vis.add_geometry(geom)
    opt = vis.get_render_option()
    opt.background_color = np.asarray((0.04, 0.04, 0.05))
    opt.point_size = 3.5
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
