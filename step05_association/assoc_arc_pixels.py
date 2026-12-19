#!/usr/bin/env python3
"""按视角增量把二维弧区域抬到三维并关联成 ``region3d``。

不跑跨图像素投票，也不用三维语义簇。从 ``index.json`` 加载全部图像，
读全库票数图，只分析 ``votes > 0`` 的像素。流程：选帧序第一帧建成初始
簇，之后一次只加一个视角，用体素覆盖判定新增或合并；一对多记合并冲突，
同视角分离弧对上同一簇记分割冲突。增量归档后再按投票裁决冲突并重分组。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ASL_pipeline import paths as pipeline
from ASL_pipeline.cache import input_digest, skip_if_cached, stamp, write_cache
from ASL_pipeline.parallel import add_jobs, ordered_map
from ASL_pipeline.progress import track
from ASL_pipeline.step04_votes.match_arc_pixels import (
    DEFAULT_ALIGN,
    DEFAULT_ASL,
    DEFAULT_IMAGE_DIR,
    DEFAULT_INDEX,
    DEFAULT_OUT,
    DEFAULT_REGION_ROOT,
    MIN_ASL_PIXELS,
    camera_center,
    list_all_members,
    load_pose,
)

from .assoc_arc_regions import (
    TAU_COVER,
    TAU_SEP_M,
    VOXEL_M,
    adjudicate_and_regroup,
    run_incremental,
    write_assoc,
)

DEFAULT_ASSOC_DIR = pipeline.ASSOCIATION


def asl_group_map(
    stem: str, asl_dir: Path, region_root: Path
) -> np.ndarray | None:
    """像素级二维弧组号。非弧为 ``-1``。先出现的组占用该像素。

    ``region.npy`` 是 1-based 线段号；组里的 ``asl_indices`` 是 0-based。

    Args:
        stem: 帧名，例如 ``frame.0045.color``。
        asl_dir: 含 ``asl_groups.json`` 的根。
        region_root: 含 ``{stem}/region.npy`` 的根。

    Returns:
        ``(H, W)`` int32；缺文件则为 ``None``。
    """
    region_path = region_root / stem / "region.npy"
    groups_path = asl_dir / stem / "asl_groups.json"
    if not region_path.is_file() or not groups_path.is_file():
        return None
    region = np.load(region_path)
    groups = json.loads(groups_path.read_text(encoding="utf-8"))
    gmap = np.full(region.shape, -1, dtype=np.int32)
    for group in groups:
        gid = int(group.get("group_id", -1))
        labels = [int(index) + 1 for index in (group.get("asl_indices") or [])]
        if gid < 0 or not labels:
            continue
        hit = np.isin(region, np.asarray(labels, dtype=region.dtype))
        assign = hit & (gmap < 0)
        gmap[assign] = gid
    return gmap


def apply_vote_mask(group_map: np.ndarray, votes: np.ndarray) -> np.ndarray:
    """只用投票结束后仍有票的像素。其余组号改成 ``-1``。

    票数图已是 ``drop_low_votes`` 之后的结果，大于 0 即有效掩膜。

    Args:
        group_map: ``(H, W)`` 二维组号，非弧为 -1。
        votes: 同尺寸票数。

    Returns:
        拷贝后的组号图。

    Raises:
        ValueError: 尺寸不一致。
    """
    if group_map.shape != votes.shape:
        raise ValueError(f"组号 {group_map.shape} 与投票 {votes.shape} 不一致")
    masked = np.asarray(group_map, dtype=np.int32).copy()
    masked[np.asarray(votes) <= 0] = -1
    return masked


def load_assoc_frames(
    stems: list[str],
    align_dir: Path,
    image_dir: Path,
    asl_dir: Path,
    region_root: Path,
    vote_dir: Path,
    min_asl: int,
) -> tuple[list[dict], list[dict]]:
    """加载全部图像，并把弧组裁到投票掩膜上。

    缺图、缺深度、缺 ASL 或缺投票的帧进入 ``missing``，不中断其余帧。
    返回的 ``frames`` 已按 ``stem`` 排序，第一帧做种子视角。

    Args:
        stems: 帧名列表，来自 ``index.json``。
        align_dir: ``output/03_geometry``。
        image_dir: RGB 目录。
        asl_dir: ASL 组 JSON 根。
        region_root: ``region.npy`` 根。
        vote_dir: ``04_votes/all/votes``，含 ``{stem}.npy``。
        min_asl: 裁完投票掩膜后的弧像素数下限。

    Returns:
        ``(frames, missing)``。每帧含 ``stem``、``pose``、``image``、
        ``depth``、``group_map``。
    """
    frames: list[dict] = []
    missing: list[dict] = []
    for stem in track(stems, "加载帧", total=len(stems)):
        reason = []
        try:
            pose = load_pose(stem, align_dir)
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
            missing.append({"stem": stem, "reason": str(exc)})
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
        group_map = asl_group_map(stem, asl_dir, region_root)
        if group_map is None:
            reason.append("无 region.npy 或 asl_groups.json")
        if reason:
            missing.append({"stem": stem, "reason": "; ".join(reason)})
            continue
        if group_map.shape != depth.shape:
            missing.append(
                {
                    "stem": stem,
                    "reason": (
                        f"ASL {group_map.shape} 与深度 {depth.shape} 不一致"
                    ),
                }
            )
            continue
        vote_path = vote_dir / f"{stem}.npy"
        if not vote_path.is_file():
            missing.append({"stem": stem, "reason": f"无投票 {vote_path}"})
            continue
        votes = np.load(vote_path)
        try:
            group_map = apply_vote_mask(group_map, votes)
        except ValueError as exc:
            missing.append({"stem": stem, "reason": str(exc)})
            continue
        n_asl = int((group_map >= 0).sum())
        if n_asl < int(min_asl):
            missing.append(
                {"stem": stem, "reason": f"ASL 像素 {n_asl} < {min_asl}"}
            )
            continue
        frames.append(
            {
                "stem": stem,
                "pose": pose,
                "image": image,
                "image_path": image_path,
                "depth": depth,
                "group_map": group_map,
                "C": camera_center(pose),
            }
        )
    frames.sort(key=lambda row: row["stem"])
    return frames, missing


def lift_group_pixels(frame: dict) -> dict:
    """把投票掩膜上的弧像素抬到世界坐标，并带上二维组号。

    Args:
        frame: ``load_assoc_frames`` 的一帧，``group_map`` 已裁到有票像素。

    Returns:
        ``u`` ``v`` 为原图像素列行，``xyz`` 为世界坐标，``local_id`` 为本帧
        组号。深度无效的像素已丢掉。
    """
    depth = frame["depth"]
    group_map = frame["group_map"]
    ys, xs = np.nonzero(group_map >= 0)
    if xs.size == 0:
        empty = np.zeros((0,), dtype=np.int32)
        return {
            "u": empty,
            "v": empty,
            "local_id": empty.copy(),
            "xyz": np.zeros((0, 3), dtype=np.float64),
        }
    local = group_map[ys, xs].astype(np.int32)
    z_val = depth[ys, xs].astype(np.float64)
    keep = np.isfinite(z_val) & (z_val > 1e-6)
    xs = xs[keep].astype(np.int32)
    ys = ys[keep].astype(np.int32)
    local = local[keep]
    z_val = z_val[keep]
    pose = frame["pose"]
    k_inv = np.linalg.inv(pose["K"])
    ones = np.ones(xs.shape[0], dtype=np.float64)
    homo = np.stack(
        (xs.astype(np.float64), ys.astype(np.float64), ones), axis=0
    )
    x_cam = (z_val * (k_inv @ homo)).T
    xyz = (x_cam - pose["t"]) @ pose["R"]
    return {"u": xs, "v": ys, "local_id": local, "xyz": xyz}


def parse_args() -> argparse.Namespace:
    """命令行。加载全部图像，不用语义簇。

    Returns:
        解析后的参数。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--align-dir", type=Path, default=DEFAULT_ALIGN)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--asl-dir", type=Path, default=DEFAULT_ASL)
    parser.add_argument("--region-root", type=Path, default=DEFAULT_REGION_ROOT)
    parser.add_argument(
        "--vote-dir",
        type=Path,
        default=DEFAULT_OUT / "all/votes",
        help="全库投票 npy 目录",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_ASSOC_DIR)
    parser.add_argument(
        "--min-asl",
        type=int,
        default=MIN_ASL_PIXELS,
        help="弧区域像素数下限",
    )
    parser.add_argument(
        "--tau-cover",
        type=float,
        default=TAU_COVER,
        help="三维体素覆盖阈值，默认 0.6",
    )
    parser.add_argument(
        "--voxel",
        type=float,
        default=VOXEL_M,
        help="关联用体素边长，米",
    )
    parser.add_argument(
        "--tau-sep",
        type=float,
        default=TAU_SEP_M,
        help="分割冲突的三维间距下限，米",
    )
    add_jobs(parser)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """从 ``index.json`` 加载全部图像，一次增量关联后写出。"""
    args = parse_args()
    identity = {
        "inputs": input_digest(
            (args.align_dir, "*/frame.json"),
            (args.align_dir, "*/depth_z.npy"),
            (args.asl_dir, "*/asl_groups.json"),
            (args.region_root, "*/region.npy"),
            (args.vote_dir, "*.npy"),
        ),
        "stage": "5",
        "index": stamp(args.index),
        "vote_dir": str(args.vote_dir),
        "min_asl": int(args.min_asl),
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
        "assoc arcs",
    ):
        return
    stems = [str(row["stem"]) for row in list_all_members(args.index)]
    print(f"assoc frames listed={len(stems)}", flush=True)
    frames, missing = load_assoc_frames(
        stems,
        args.align_dir,
        args.image_dir,
        args.asl_dir,
        args.region_root,
        args.vote_dir,
        args.min_asl,
    )
    if not frames:
        raise SystemExit(f"没有可加载的帧。missing={missing}")
    print(f"loaded={len(frames)} missing={len(missing)}", flush=True)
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
