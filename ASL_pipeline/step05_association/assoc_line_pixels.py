"""将通过投票的同源普通线像素关联为三维簇，输出到 05_association/lines。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ASL_pipeline import paths
from ASL_pipeline.cache import input_digest, skip_if_cached, stamp, write_cache
from ASL_pipeline.parallel import add_jobs, ordered_map
from ASL_pipeline.progress import track
from ASL_pipeline.step04_votes.match_arc_pixels import (
    camera_center,
    list_all_members,
    load_pose,
)
from ASL_pipeline.step05_association.assoc_arc_pixels import (
    TAU_COVER,
    TAU_SEP_M,
    VOXEL_M,
    apply_vote_mask,
    lift_group_pixels,
)
from ASL_pipeline.step05_association.assoc_arc_regions import (
    adjudicate_and_regroup,
    run_incremental,
    write_assoc,
)


def fit_line_pca(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回三维点集的质心和单位主方向。

    Args:
      pts: ``(N, 3)`` 世界坐标。

    Returns:
      质心与单位方向。
    """
    center = pts.mean(axis=0)
    centered = pts - center
    if len(pts) < 2 or np.allclose(centered, 0.0):
        return center, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    norm = np.linalg.norm(direction)
    if norm < 1e-12:
        return center, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return center, direction / norm


def line_pair_compatible(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    max_angle_deg: float = 8.0,
    max_dist_m: float = 0.015,
) -> bool:
    """检验两组三维直线点云的方向夹角与支撑直线距离。

    Args:
      pts_a: 第一组点。
      pts_b: 第二组点。
      max_angle_deg: 无向夹角上限，度。
      max_dist_m: 支撑直线距离中位数上限，米。

    Returns:
      两项都达标则为真。点数不足 3 时视为可关联。
    """
    if len(pts_a) < 3 or len(pts_b) < 3:
        return True
    ca, da = fit_line_pca(pts_a)
    cb, db = fit_line_pca(pts_b)
    cos_theta = float(np.clip(abs(np.dot(da, db)), 0.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_theta)))
    if angle_deg > max_angle_deg:
        return False

    diff_ab = pts_a - cb
    proj_ab = np.outer(diff_ab @ db, db)
    dist_ab = np.median(np.linalg.norm(diff_ab - proj_ab, axis=1))

    diff_ba = pts_b - ca
    proj_ba = np.outer(diff_ba @ da, da)
    dist_ba = np.median(np.linalg.norm(diff_ba - proj_ba, axis=1))

    return max(float(dist_ab), float(dist_ba)) <= max_dist_m


def load_line_assoc_frames(
    stems: list[str],
    align_dir: Path,
    asl_dir: Path,
    vote_dir: Path,
    min_line_pixels: int,
) -> tuple[list[dict], list[str]]:
    """加载投票后的同源普通线区域图、原图、深度与相机位姿。

    普通线区域图以 0 为背景。关联和叠图沿用弧分支约定，把背景改成 ``-1``。

    Args:
      stems: 帧名列表。
      align_dir: ``output/03_geometry``。
      asl_dir: 含 ``non_asl_region.npy`` 的根。
      vote_dir: ``04_votes/lines/votes``。
      min_line_pixels: 投票后直线像素数下限。

    Returns:
      ``(frames, missing)``。
    """
    frames = []
    missing = []
    for stem in track(stems, "加载直线帧", total=len(stems)):
        vote_path = vote_dir / f"{stem}.npy"
        region_path = asl_dir / stem / "non_asl_region.npy"
        depth_path = align_dir / stem / "depth_z.npy"
        if not (
            vote_path.is_file()
            and region_path.is_file()
            and depth_path.is_file()
        ):
            missing.append(stem)
            continue
        votes = np.load(vote_path)
        region = np.load(region_path).astype(np.int32)
        # 弧分支用 -1 表示背景；直线区域图的 0 必须先改掉，否则抬点会吃进背景。
        group_map = np.where(region > 0, region, -1).astype(np.int32)
        group_map = apply_vote_mask(group_map, votes)
        if int(np.count_nonzero(group_map > 0)) < min_line_pixels:
            missing.append(stem)
            continue
        pose = load_pose(stem, align_dir)
        image_path = paths.IMAGES / pose["image_name"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        frames.append(
            {
                "stem": stem,
                "group_map": group_map,
                "depth": np.load(depth_path),
                "pose": pose,
                "image": image,
                "image_path": image_path,
                "C": camera_center(pose),
            }
        )
    frames.sort(key=lambda row: row["stem"])
    return frames, missing


def parse_args() -> argparse.Namespace:
    """解析直线关联命令行。

    Returns:
      解析后的参数。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index", type=Path, default=paths.GEOMETRY / "index.json"
    )
    parser.add_argument("--align-dir", type=Path, default=paths.GEOMETRY)
    parser.add_argument("--asl-dir", type=Path, default=paths.ASL)
    parser.add_argument(
        "--vote-dir", type=Path, default=paths.VOTES / "lines" / "votes"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=paths.ASSOCIATION / "lines"
    )
    parser.add_argument("--min-line-pixels", type=int, default=30)
    parser.add_argument("--tau-cover", type=float, default=TAU_COVER)
    parser.add_argument("--voxel", type=float, default=VOXEL_M)
    parser.add_argument("--tau-sep", type=float, default=TAU_SEP_M)
    add_jobs(parser)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """加载直线投票帧，增量关联后写出三维簇。"""
    args = parse_args()
    identity = {
        "inputs": input_digest(
            (args.align_dir, "*/frame.json"),
            (args.align_dir, "*/depth_z.npy"),
            (args.asl_dir, "*/non_asl_region.npy"),
            (args.vote_dir, "*.npy"),
        ),
        "stage": "5-lines",
        "index": stamp(args.index),
        "vote_dir": str(args.vote_dir),
        "min_line_pixels": int(args.min_line_pixels),
        "tau_cover": float(args.tau_cover),
        "voxel": float(args.voxel),
        "tau_sep": float(args.tau_sep),
        "vote_summary": stamp(args.vote_dir.parent / "summary.json"),
    }
    if skip_if_cached(
        args.overwrite,
        args.out_dir / "cache.json",
        identity,
        [
            args.out_dir / "clusters.npz",
            args.out_dir / "lookup.json",
            args.out_dir / "conflicts.json",
        ],
        "assoc lines",
    ):
        return
    stems = [str(row["stem"]) for row in list_all_members(args.index)]
    frames, missing = load_line_assoc_frames(
        stems,
        args.align_dir,
        args.asl_dir,
        args.vote_dir,
        args.min_line_pixels,
    )
    if not frames:
        raise SystemExit(f"没有可加载的直线帧。missing={missing}")
    print(f"line assoc loaded={len(frames)} missing={len(missing)}", flush=True)
    # 反投影只读各帧，后续增量关联仍按原始帧序执行。
    lifted = ordered_map(lift_group_pixels, frames, args.jobs)
    lifts = {
        frame["stem"]: points
        for frame, points in zip(
            frames, track(lifted, "三维反投影", total=len(frames)), strict=True
        )
    }
    state = run_incremental(
        frames,
        lifts,
        tau=float(args.tau_cover),
        voxel_m=float(args.voxel),
        tau_sep=float(args.tau_sep),
    )
    state = adjudicate_and_regroup(
        state,
        lifts,
        tau=float(args.tau_cover),
        voxel_m=float(args.voxel),
        tau_sep=float(args.tau_sep),
    )
    write_assoc(
        args.out_dir,
        state,
        frames,
        tau=float(args.tau_cover),
        voxel_m=float(args.voxel),
        tau_sep=float(args.tau_sep),
    )
    print(
        f"wrote {args.out_dir} clusters={len(state['clusters'])} "
        f"lookup={len(state['lookup'])} "
        f"conflicts={len(state['conflicts'])}",
        flush=True,
    )
    write_cache(args.out_dir / "cache.json", identity)


if __name__ == "__main__":
    main()
