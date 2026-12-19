"""对同源普通线做跨视角几何投票，输出到 04_votes/lines。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ASL_pipeline import paths
from ASL_pipeline.cache import (
    input_digest,
    skip_if_cached,
    stamp,
    vote_products,
    write_cache,
)
from ASL_pipeline.parallel import add_jobs
from ASL_pipeline.progress import track
from ASL_pipeline.step04_votes import match_arc_pixels as arc_votes


def load_line_frames(
    members: list[dict],
    asl_dir: Path,
    align_dir: Path,
) -> list[dict]:
    """加载成员帧的同源普通线掩膜、图像、深度与相机位姿。"""
    frames = []
    for member in track(members, "加载直线投票帧", total=len(members)):
        stem = member["stem"]
        region_path = asl_dir / stem / "non_asl_region.npy"
        if not region_path.is_file():
            raise FileNotFoundError(f"缺少同源普通线区域图: {region_path}")
        region = np.load(region_path)
        mask = region > 0
        image_path = paths.IMAGES / f"{stem}.jpg"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")
        depth = np.load(align_dir / stem / "depth_z.npy")
        pose = arc_votes.load_pose(stem, align_dir)
        frames.append(
            {
                "stem": stem,
                "region_id": 0,
                "image_path": image_path,
                "image": image,
                "depth": depth,
                "pose": pose,
                "C": arc_votes.camera_center(pose),
                "asl": mask,
            }
        )
    return frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asl-dir", type=Path, default=paths.ASL)
    parser.add_argument("--align-dir", type=Path, default=paths.GEOMETRY)
    parser.add_argument("--out-dir", type=Path, default=paths.VOTES / "lines")
    parser.add_argument("--depth-tol", type=float, default=0.05)
    parser.add_argument("--atol", type=int, default=0)
    parser.add_argument("--min-votes", type=int, default=5)
    parser.add_argument("--write-pairs", action="store_true")
    add_jobs(parser)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    identity = {
        "inputs": input_digest(
            (args.align_dir, "*/frame.json"),
            (args.align_dir, "*/depth_z.npy"),
            (args.asl_dir, "*/non_asl_region.npy"),
        ),
        "stage": "4-lines",
        "index": stamp(args.align_dir / "index.json"),
        "depth_tol": float(args.depth_tol),
        "atol": int(args.atol),
        "min_votes": int(args.min_votes),
        "write_pairs": bool(args.write_pairs),
    }
    if skip_if_cached(
        args.overwrite,
        args.out_dir / "cache.json",
        identity,
        vote_products(args.out_dir),
        "votes lines",
    ):
        return
    members = arc_votes.list_all_members(args.align_dir / "index.json")
    frames = load_line_frames(members, args.asl_dir, args.align_dir)
    pairs = arc_votes.select_pairs(frames, None)
    pair_rows, vote_maps, pair_vis = arc_votes.run_matching(
        frames,
        pairs,
        depth_tol=args.depth_tol,
        atol=args.atol,
        write_pairs=args.write_pairs,
        jobs=args.jobs,
    )
    arc_votes.drop_low_votes(vote_maps, args.min_votes)
    arc_votes.write_bundle(
        args.out_dir,
        {"cluster_id": "lines", "n_members": len(frames)},
        frames,
        [],
        pair_rows,
        vote_maps,
        pair_vis,
    )
    write_cache(args.out_dir / "cache.json", identity)


if __name__ == "__main__":
    main()
