"""从关联的直线三维簇拟合有限三维直线段，输出到 06_fit/lines.json。"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ASL_pipeline import paths
from ASL_pipeline.cache import input_digest, skip_if_cached, stamp, write_cache
from ASL_pipeline.progress import track
from ASL_pipeline.step04_votes.match_arc_pixels import camera_center, load_pose
from ASL_pipeline.step05_association.view_assoc import cluster_colors
from ASL_pipeline.step06_fit.filter_features import add_options, final_file


def _orthonormal_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """给定单位方向 d，返回正交于 d 的两个单位向量 (u, v)。"""
    d = d / np.linalg.norm(d)
    ref = (
        np.array([1.0, 0.0, 0.0])
        if abs(d[0]) < 0.9
        else np.array([0.0, 1.0, 0.0])
    )
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    v /= np.linalg.norm(v)
    return u, v


def solve_support_line_from_planes(
    planes: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """由多视角反投影平面 (n_i, b_i) 求解支撑直线 X(t)=C+td。

    Returns:
        (C, d, cond_ratio): 最近点 C、单位方向 d、以及平面法向矩阵的稳定度指标。
    """
    n = planes[:, :3]
    b = planes[:, 3]
    w = (
        np.ones(len(planes), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    w = w / max(float(w.sum()), 1e-12)

    mat = (n * w[:, None]).T @ n
    eigvals, eigvecs = np.linalg.eigh(mat)
    d = eigvecs[:, 0]
    d = d / np.linalg.norm(d)

    # 次小特征值与最大特征值之比反映多视角平面是否近似平行。
    cond_ratio = float(eigvals[1] / max(eigvals[2], 1e-12))

    u, v = _orthonormal_basis(d)
    uv = np.stack([u, v], axis=1)  # (3, 2)
    a_mat = n @ uv  # (M, 2)
    sw = np.sqrt(w)[:, None]
    ab, *_ = np.linalg.lstsq(a_mat * sw, -b * sw[:, 0], rcond=None)
    c = uv @ ab
    return c, d, cond_ratio


def fit_line_ransac(
    pts: np.ndarray,
    dist_thresh: float = 0.015,
    n_iter: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """从三维点云用 RANSAC 拟合支撑直线 X(t)=C+td，保证 C^T d = 0。"""
    if len(pts) < 2:
        c = pts[0] if len(pts) == 1 else np.zeros(3, dtype=np.float64)
        d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return c - np.dot(c, d) * d, d

    rng = np.random.default_rng(seed)
    best_inliers = None
    best_count = -1
    n_pts = len(pts)
    for _ in range(min(n_iter, max(1, n_pts * (n_pts - 1) // 2))):
        idx = rng.choice(n_pts, size=2, replace=False)
        p0, p1 = pts[idx[0]], pts[idx[1]]
        d = p1 - p0
        norm = np.linalg.norm(d)
        if norm < 1e-9:
            continue
        d = d / norm
        diff = pts - p0
        perp = diff - np.outer(diff @ d, d)
        dists = np.linalg.norm(perp, axis=1)
        inliers = dists <= dist_thresh
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    sel = (
        pts[best_inliers]
        if best_inliers is not None and best_count >= 2
        else pts
    )
    mean = sel.mean(axis=0)
    _, _, vh = np.linalg.svd(sel - mean, full_matrices=False)
    d = vh[0] / np.linalg.norm(vh[0])
    c = mean - np.dot(mean, d) * d
    return c, d


def optimize_support_line(
    c_init: np.ndarray,
    d_init: np.ndarray,
    views: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """在簇附近有界优化，投影误差未下降或求解失败时保留初值。

    Args:
        c_init: 支撑线上距原点最近的点。
        d_init: 初始单位方向。
        views: 按帧合并的有效像素、相机及可选深度点。

    Returns:
        沿用原始参数约定的最近点和单位方向。
    """
    if len(views) < 2:
        return c_init, d_init
    basis = np.stack(_orthonormal_basis(d_init))
    # 围绕可见部分旋转，避免世界原点离簇较远时放大角度扰动。
    points = [v["xyz"] for v in views if "xyz" in v]
    anchor = c_init
    if points:
        anchor = c_init + np.median(np.vstack(points) @ d_init) * d_init
    cameras = np.stack([v["K"] @ v["R"] for v in views])
    offsets = np.stack([v["K"] @ v["t"] for v in views])
    counts = np.array([len(v["uv"]) for v in views])
    uv = np.vstack([v["uv"] for v in views])
    frame = np.repeat(np.arange(len(views)), counts)
    starts = np.cumsum(counts) - counts

    def unpack(x):
        direction = d_init + x[:2] @ basis
        return anchor + x[2:] @ basis, direction / np.linalg.norm(direction)

    def distances(x):
        center, direction = unpack(x)
        projected = cameras @ center + offsets
        lines = np.cross(projected, cameras @ direction)
        norms = np.linalg.norm(lines[:, :2], axis=1)
        lines /= np.maximum(norms[:, None], 1e-9)
        residual = np.abs(
            np.einsum("ij,ij->i", uv, lines[frame, :2]) + lines[frame, 2]
        )
        means = np.add.reduceat(residual, starts) / counts
        return np.where((norms > 1e-9) & (projected[:, 2] > 1e-4), means, 50.0)

    bounds = np.array([0.25, 0.25, 0.03, 0.03])
    zero = np.zeros(4)
    result = least_squares(
        distances,
        zero,
        bounds=(-bounds, bounds),
        loss="huber",
        f_scale=2.0,
        max_nfev=40,
    )
    if (
        not result.success
        or not distances(result.x).mean() < distances(zero).mean()
    ):
        return c_init, d_init
    center, direction = unpack(result.x)
    return center - (center @ direction) * direction, direction


def ray_line_closest_params(
    c: np.ndarray,
    d: np.ndarray,
    origin: np.ndarray,
    rays: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算世界射线与支撑直线的最近点参数 ``(t*, lambda*)``。"""
    b = np.einsum("ij,j->i", rays, d)
    denom = 1.0 - b * b
    valid = denom > 1e-4
    w0 = origin - c
    d_dot_w0 = float(np.dot(d, w0))
    r_dot_w0 = np.einsum("ij,j->i", rays, w0)

    t_star = np.zeros(len(rays), dtype=np.float64)
    lam_star = np.zeros(len(rays), dtype=np.float64)
    t_star[valid] = (d_dot_w0 - b[valid] * r_dot_w0[valid]) / denom[valid]
    lam_star[valid] = (b[valid] * d_dot_w0 - r_dot_w0[valid]) / denom[valid]
    valid = valid & (lam_star > 0.0)
    return t_star, lam_star, valid


def trim_and_split_line(
    c: np.ndarray,
    d: np.ndarray,
    views: list[dict],
    bin_size: float = 0.02,
    min_views: int = 2,
    max_gap_bins: int = 3,
    min_length: float = 0.02,
) -> list[dict]:
    """按独立帧统计有限区间，深度样本优先于无深度射线。

    Args:
        c: 支撑线参考点。
        d: 单位方向。
        views: 含帧名和有效观测的列表，缺少深度时使用射线最近点。
        bin_size: 沿线分箱宽度，单位米。
        min_views: 每格所需的独立帧数。
        max_gap_bins: 可以跨越的连续空格数。
        min_length: 最短保留长度，单位米。

    Returns:
        由实际观测范围截断的有限段列表。
    """
    all_t = []
    all_frames = []
    frame_ids = {}
    for index, view in enumerate(views):
        frame_idx = frame_ids.setdefault(
            view.get("stem", index), len(frame_ids)
        )
        if "xyz" in view:
            # 使用实测深度在支撑线上的垂足，近乎平行的射线也不会无限外推。
            delta = view["xyz"] - c
            t = delta @ d
            valid = np.linalg.norm(delta - t[:, None] * d, axis=1) < 0.05
            if valid.any():
                all_t.append(t[valid])
                all_frames.append(
                    np.full(valid.sum(), frame_idx, dtype=np.int32)
                )
            continue
        uv = view["uv"]
        if len(uv) == 0:
            continue
        ones = np.ones((len(uv), 1), dtype=np.float64)
        hom = np.hstack([uv, ones])
        k_inv = np.linalg.inv(view["K"])
        rays_cam = (k_inv @ hom.T).T
        rays_world = (view["R"].T @ rays_cam.T).T
        rays_world /= np.linalg.norm(rays_world, axis=1, keepdims=True)
        origin = view["origin"]
        t_star, _, valid = ray_line_closest_params(c, d, origin, rays_world)
        if np.any(valid):
            all_t.append(t_star[valid])
            all_frames.append(
                np.full(int(np.count_nonzero(valid)), frame_idx, dtype=np.int32)
            )

    if not all_t:
        return []
    t_vals = np.concatenate(all_t)
    f_vals = np.concatenate(all_frames)
    t_min = float(np.min(t_vals))
    t_max = float(np.max(t_vals))
    n_bins = max(1, int(np.ceil((t_max - t_min) / bin_size)) + 1)
    bin_idx = np.clip(
        ((t_vals - t_min) / bin_size).astype(np.int32), 0, n_bins - 1
    )

    # 一个相机的重复像素和不同局部编号最多贡献一票。
    codes = np.unique(f_vals.astype(np.int64) * n_bins + bin_idx)
    support_counts = np.bincount(codes % n_bins, minlength=n_bins)
    active = support_counts >= min_views
    if not np.any(active):
        return []

    # 填补不超过 max_gap_bins 的短空缺。
    filled = active.copy()
    idx = 0
    while idx < n_bins:
        if not filled[idx]:
            idx += 1
            continue
        end = idx
        while end + 1 < n_bins and filled[end + 1]:
            end += 1
        gap_start = end + 1
        gap_end = gap_start
        while gap_end < n_bins and not filled[gap_end]:
            gap_end += 1
        if gap_end < n_bins and (gap_end - gap_start) <= max_gap_bins:
            filled[gap_start:gap_end] = True
            idx = gap_end
        else:
            idx = end + 1

    segments = []
    idx = 0
    while idx < n_bins:
        if not filled[idx]:
            idx += 1
            continue
        end = idx
        while end + 1 < n_bins and filled[end + 1]:
            end += 1
        t_s = t_min + idx * bin_size
        t_e = min(t_max, t_min + (end + 1) * bin_size)
        if t_e - t_s >= min_length:
            segments.append(
                {
                    "t_start": float(t_s),
                    "t_end": float(t_e),
                    "start": (c + t_s * d).tolist(),
                    "end": (c + t_e * d).tolist(),
                    "length_m": float(t_e - t_s),
                }
            )
        idx = end + 1
    return segments


def _load_non_asl_endpoints(
    asl_dir: Path, stem: str
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """读取一帧同源普通线的齐次端点。

    Args:
      asl_dir: 第 2 步输出根。
      stem: 帧名。

    Returns:
      线段 id 到起点、终点齐次坐标。
    """
    csv_path = asl_dir / stem / "non_asl_segments.csv"
    endpoints: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with csv_path.open("r", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            seg_id = int(row["id"])
            start = np.array(
                [float(row["x1"]), float(row["y1"]), 1.0], dtype=np.float64
            )
            end = np.array(
                [float(row["x2"]), float(row["y2"]), 1.0], dtype=np.float64
            )
            endpoints[seg_id] = (start, end)
    return endpoints


def index_line_pixels(
    region: np.ndarray, votes: np.ndarray
) -> dict[int, np.ndarray]:
    """把一帧里投票有效的普通线像素按线段号分组。

    Args:
      region: ``non_asl_region.npy``，0 为背景。
      votes: 同尺寸直线票数图。

    Returns:
      线段号到 ``(N, 2)`` 像素坐标 ``(u, v)``。
    """
    mask = (region > 0) & (votes > 0)
    rows, cols = np.nonzero(mask)
    ids = region[rows, cols]
    table: dict[int, np.ndarray] = {}
    for local_id in np.unique(ids):
        hit = ids == local_id
        table[int(local_id)] = np.column_stack((cols[hit], rows[hit])).astype(
            np.float64
        )
    return table


def line_observation_uv(
    stem: str,
    local_id: int,
    asl_dir: Path,
    vote_dir: Path,
) -> np.ndarray:
    """取一帧中属于该直线且投票有效的像素。

    Args:
      stem: 帧名。
      local_id: ``non_asl_region.npy`` 中的线段号。
      asl_dir: 第 2 步输出根。
      vote_dir: 直线票数图目录。

    Returns:
      ``(N, 2)`` 像素坐标 ``(u, v)``。
    """
    region = np.load(asl_dir / stem / "non_asl_region.npy")
    votes = np.load(vote_dir / f"{stem}.npy")
    table = index_line_pixels(region, votes)
    if local_id not in table:
        return np.zeros((0, 2), dtype=np.float64)
    return table[local_id]


_WORKER_FRAMES: dict[str, dict] = {}
_WORKER_XYZ: np.ndarray | None = None
_WORKER_REGION: np.ndarray | None = None


def load_line_frame_cache(
    stems: list[str],
    align_dir: Path,
    asl_dir: Path,
    vote_dir: Path,
) -> dict[str, dict]:
    """预加载直线拟合所需的位姿、端点和按线段号索引的像素。

    Args:
      stems: 需要读取的帧名。
      align_dir: 几何目录。
      asl_dir: 第 2 步输出根。
      vote_dir: 直线票数图目录。

    Returns:
      帧名到位姿、只读深度映射、端点和有效像素的字典。
    """
    frames = {}
    for stem in track(stems, "预加载直线帧", total=len(stems)):
        region = np.load(asl_dir / stem / "non_asl_region.npy")
        votes = np.load(vote_dir / f"{stem}.npy")
        frames[stem] = {
            "pose": load_pose(stem, align_dir),
            "depth": np.load(align_dir / stem / "depth_z.npy", mmap_mode="r"),
            "segs": _load_non_asl_endpoints(asl_dir, stem),
            "uv": index_line_pixels(region, votes),
        }
    return frames


def _init_line_worker(
    frames: dict[str, dict], xyz: np.ndarray, region3d: np.ndarray
) -> None:
    """把只读拟合数据放到子进程全局变量，避免逐簇重复 pickle。"""
    global _WORKER_FRAMES, _WORKER_XYZ, _WORKER_REGION
    _WORKER_FRAMES = frames
    _WORKER_XYZ = xyz
    _WORKER_REGION = region3d


def fit_line_cluster(item: tuple[str, list[dict]]) -> dict | None:
    """拟合一个直线簇，供主进程或进程池调用。

    Args:
      item: ``(region3d 字符串, 二维观测列表)``。

    Returns:
      成功时返回线段记录，点数不足或没有有效段时返回 ``None``。
    """
    r3d_str, obs_list = item
    r3d = int(r3d_str)
    pts = _WORKER_XYZ[r3d == _WORKER_REGION]
    if len(pts) < 3:
        return None

    seed = fit_line_ransac(pts)
    c_seed, d_seed = seed
    distance = np.linalg.norm(np.cross(pts - c_seed, d_seed), axis=1)
    inliers = pts[distance <= 0.015]
    if len(inliers) < 3:
        return None
    tree = cKDTree(inliers)
    planes = []
    weights = []
    views = []
    empty = np.zeros((0, 2), dtype=np.float64)
    for obs in obs_list:
        stem = obs["stem"]
        local_id = int(obs["local_id"])
        frame = _WORKER_FRAMES[stem]
        pose = frame["pose"]
        k_mat = np.asarray(pose["K"], dtype=np.float64)
        r_mat = np.asarray(pose["R"], dtype=np.float64)
        t_vec = np.asarray(pose["t"], dtype=np.float64)
        uv = frame["uv"].get(local_id, empty)
        if not len(uv):
            continue
        u, v = uv.astype(np.intp).T
        z = frame["depth"][v, u]
        valid = np.isfinite(z) & (z > 0)
        uv = uv[valid]
        hom = np.column_stack((uv, np.ones(len(uv))))
        xyz = (z[valid, None] * (hom @ np.linalg.inv(k_mat).T) - t_vec) @ r_mat
        # 先用真实三维内点筛除邻边与错误深度，再合并同帧的局部线段。
        near = tree.query(xyz)[0] < 0.04
        uv, xyz = uv[near], xyz[near]
        if not len(uv):
            continue
        views.append(
            {
                "stem": stem,
                "K": k_mat,
                "R": r_mat,
                "t": t_vec,
                "origin": camera_center(pose),
                "uv": uv,
                "xyz": xyz,
            }
        )
        if local_id in frame["segs"]:
            p_s, p_e = frame["segs"][local_id]
            plane = (k_mat @ np.hstack([r_mat, t_vec[:, None]])).T @ np.cross(
                p_s, p_e
            )
            n_norm = float(np.linalg.norm(plane[:3]))
            if n_norm > 1e-9:
                planes.append(plane / n_norm)
                weights.append(max(1.0, float(len(uv))))

    views = _merge_views(views)
    if len(views) < 2:
        return None
    # 评分样本独立于候选，避免用候选自身投影生成的点给自己评分。
    sample = _grid_sample(np.vstack([v["xyz"] for v in views]))
    if len(sample) < 3:
        return None
    center = sample.mean(axis=0)
    _, _, axes = np.linalg.svd(sample - center, full_matrices=False)
    direction = axes[0]
    seeds = {
        "ransac": seed,
        "pca": (center - (center @ direction) * direction, direction),
    }
    if len(planes) >= 2:
        c, d, ratio = solve_support_line_from_planes(
            np.asarray(planes), np.asarray(weights)
        )
        if ratio >= 1e-3:
            seeds["planes"] = (c, d)
    return _compete(r3d, sample, views, seeds)


def _grid_sample(points):
    """在世界坐标按 4 mm 网格去重，每格保留一个真实深度样本。"""
    keys = np.round(points / 0.004)
    return points[np.unique(keys, axis=0, return_index=True)[1]]


def _merge_views(views):
    """同帧局部线段共用一票，网格去重同步保留对应二维像素。"""
    groups = {}
    for view in views:
        groups.setdefault(view["stem"], []).append(view)
    merged = []
    for group in groups.values():
        xyz = np.vstack([v["xyz"] for v in group])
        uv = np.vstack([v["uv"] for v in group])
        keep = np.unique(np.round(xyz / 0.004), axis=0, return_index=True)[1]
        merged.append(dict(group[0], xyz=xyz[keep], uv=uv[keep]))
    return merged


def _score_segments(segments, sample, tree):
    """按约 4 mm 等距采样所有有限段，双向平均最近距离之和以毫米计。"""
    if not segments:
        return np.inf
    curve = np.vstack(
        [
            np.linspace(
                seg["start"],
                seg["end"],
                max(2, int(np.ceil(seg["length_m"] / 0.004)) + 1),
            )
            for seg in segments
        ]
    )
    return float(
        1000
        * (tree.query(curve)[0].mean() + cKDTree(curve).query(sample)[0].mean())
    )


def _compete(region, sample, views, seeds):
    """同样本比较优化前后及不同初值，空段和非有限结果不参与竞争。"""
    tree = cKDTree(sample)
    candidates = {}
    losses = {}
    for name, (c, d) in seeds.items():
        segments = trim_and_split_line(c, d, views)
        score = _score_segments(segments, sample, tree)
        state = "kept_initial"
        try:
            new_c, new_d = optimize_support_line(c, d, views)
            if not (np.array_equal(new_c, c) and np.array_equal(new_d, d)):
                refined = trim_and_split_line(new_c, new_d, views)
                refined_score = _score_segments(refined, sample, tree)
                if refined_score < score:
                    c, d, segments, score = new_c, new_d, refined, refined_score
                    state = "optimized"
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            # 优化异常不应丢失已经成功截断的初值。
            state = "kept_initial"
        if np.isfinite(score):
            candidates[name] = (c, d, segments, state)
            losses[name] = score
    if not losses:
        return None
    selected = min(losses, key=losses.get)
    c, d, segments, state = candidates[selected]
    return {
        "region3d": region,
        "center": c.tolist(),
        "direction": d.tolist(),
        "n_views": len(views),
        "sample_count": len(sample),
        "selected": selected,
        "candidate_loss_mm": losses,
        "refinement": state,
        "segments": segments,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assoc-dir", type=Path, default=paths.ASSOCIATION / "lines"
    )
    parser.add_argument("--align-dir", type=Path, default=paths.GEOMETRY)
    parser.add_argument("--asl-dir", type=Path, default=paths.ASL)
    parser.add_argument(
        "--vote-dir", type=Path, default=paths.VOTES / "lines" / "votes"
    )
    parser.add_argument(
        "--out-json", type=Path, default=paths.FIT / "lines.json"
    )
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument(
        "--cameras",
        action="store_true",
        help="同时画参与拟合的相机锥体",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--jobs",
        type=int,
        default=8,
        help="直线簇拟合的进程数，1 表示串行",
    )
    add_options(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    clusters_path = args.assoc_dir / "clusters.npz"
    lookup_path = args.assoc_dir / "lookup.json"
    if not (clusters_path.is_file() and lookup_path.is_file()):
        raise SystemExit(f"缺少第 5 步直线关联输出: {args.assoc_dir}")

    data = np.load(clusters_path)
    xyz = data["xyz"]
    region3d = data["region3d"]
    lookup = json.loads(lookup_path.read_text(encoding="utf-8"))
    to_2d = lookup["to_2d"]
    identity = {
        "inputs": input_digest(
            (args.align_dir, "*/frame.json"),
            (args.align_dir, "*/depth_z.npy"),
            (args.asl_dir, "*/non_asl_region.npy"),
            (args.asl_dir, "*/non_asl_segments.csv"),
            (args.vote_dir, "*.npy"),
        ),
        "stage": "6-lines",
        "fit_version": 2,
        "clusters": stamp(clusters_path),
        "lookup": stamp(lookup_path),
    }
    cache_path = args.out_json.parent / "cache_lines.json"
    if skip_if_cached(
        args.overwrite or not cache_path.is_file(),
        cache_path,
        identity,
        [args.out_json],
        "fit lines",
    ):
        display_path = final_file(args.out_json, args, True)
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))
        # 命中拟合缓存后仅补缺失的导出，显示相机只需重新读取位姿。
        out = args.out_json.parent
        ready = (out / "lines_cloud.ply").is_file() and (
            not payload["lines"] or (out / "lines.ply").is_file()
        )
        if args.no_window and ready:
            return
        poses = {}
        if args.cameras and not args.no_window:
            stems = {obs["stem"] for group in to_2d.values() for obs in group}
            poses = {stem: load_pose(stem, args.align_dir) for stem in stems}
        export_line_visualization(
            xyz,
            region3d,
            payload["lines"],
            args.out_json.parent,
            poses,
            cameras=args.cameras,
            write_files=not ready,
            display_path=display_path,
            show_window=not args.no_window,
        )
        return

    stems = sorted(
        {obs["stem"] for obs_list in to_2d.values() for obs in obs_list}
    )
    frames = load_line_frame_cache(
        stems, args.align_dir, args.asl_dir, args.vote_dir
    )
    clusters = sorted(to_2d.items(), key=lambda item: int(item[0]))
    if args.jobs == 1:
        _init_line_worker(frames, xyz, region3d)
        fitted = [
            fit_line_cluster(item)
            for item in track(clusters, "拟合直线", total=len(clusters))
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=args.jobs,
            initializer=_init_line_worker,
            initargs=(frames, xyz, region3d),
        ) as pool:
            fitted = list(
                track(
                    pool.map(fit_line_cluster, clusters),
                    "拟合直线",
                    total=len(clusters),
                )
            )
    results = [item for item in fitted if item is not None]
    pose_cache = {stem: frames[stem]["pose"] for stem in frames}

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps({"lines": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"fitted {len(results)} line clusters -> {args.out_json}", flush=True)
    export_line_visualization(
        xyz,
        region3d,
        results,
        args.out_json.parent,
        pose_cache,
        display_path=final_file(args.out_json, args, True),
        cameras=args.cameras,
        show_window=not args.no_window,
    )
    write_cache(cache_path, identity)


def fitted_line_set(results: list[dict]):
    """把拟合得到的有限线段收成 Open3D LineSet。

    Args:
      results: 含 ``region3d`` 与 ``segments`` 的拟合结果。

    Returns:
      按簇着色的线段集。没有线段时返回空 LineSet。
    """
    import open3d as o3d

    points = []
    edges = []
    colors = []
    palette = cluster_colors(
        np.asarray([item["region3d"] for item in results], dtype=np.int32)
    )
    for item, color in zip(results, palette, strict=True):
        for seg in item["segments"]:
            index = len(points)
            points.append(seg["start"])
            points.append(seg["end"])
            edges.append([index, index + 1])
            colors.append(color)
    line_set = o3d.geometry.LineSet()
    if edges:
        line_set.points = o3d.utility.Vector3dVector(
            np.asarray(points, dtype=np.float64)
        )
        line_set.lines = o3d.utility.Vector2iVector(
            np.asarray(edges, dtype=np.int32)
        )
        line_set.colors = o3d.utility.Vector3dVector(
            np.asarray(colors, dtype=np.float64)
        )
    return line_set


def load_fitted_line_set(path: Path):
    """从 ``lines.json`` 读取拟合线段。

    Args:
      path: 第 6 步直线结果。

    Returns:
      Open3D LineSet。
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    return fitted_line_set(payload["lines"])


def line_geometries(
    xyz: np.ndarray, region3d: np.ndarray, results: list[dict]
) -> tuple:
    """构造按簇着色的点云和拟合线段。

    Args:
      xyz: ``(N, 3)`` 关联点。
      region3d: ``(N,)`` 簇号。
      results: 拟合结果，含 ``region3d`` 与 ``segments``。

    Returns:
      ``(cloud, line_set)``。没有线段时 ``line_set`` 为空几何。
    """
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.colors = o3d.utility.Vector3dVector(cluster_colors(region3d))
    return cloud, fitted_line_set(results)


def export_line_visualization(
    xyz: np.ndarray,
    region3d: np.ndarray,
    results: list[dict],
    out_dir: Path,
    poses: dict[str, dict],
    cameras: bool,
    show_window: bool,
    write_files: bool = True,
    display_path: Path | None = None,
) -> None:
    """写出直线点云和线段，必要时打开 Open3D 窗口。

    Args:
      xyz: 关联点。
      region3d: 簇号。
      results: 拟合线段。
      out_dir: 可视化输出目录，默认 ``06_fit``。
      poses: 帧名到位姿。
      cameras: 为真时叠加相机锥体。
      show_window: 为真且有显示环境时弹窗。
      write_files: 缓存齐全时跳过磁盘写入。
      display_path: 仅供窗口使用的筛选结果，原始 PLY 始终保留。
    """
    import os

    import open3d as o3d

    from ASL_pipeline.camera_view import frustum_from_pose

    cloud, line_set = line_geometries(xyz, region3d, results)
    ply_path = out_dir / "lines_cloud.ply"
    line_path = out_dir / "lines.ply"
    if write_files:
        if not o3d.io.write_point_cloud(str(ply_path), cloud):
            raise OSError(f"无法写入 {ply_path}")
        if len(line_set.lines) > 0:
            if not o3d.io.write_line_set(str(line_path), line_set):
                raise OSError(f"无法写入 {line_path}")
        else:
            line_path.unlink(missing_ok=True)
        print(f"ply={ply_path} lines={line_path}", flush=True)
    if not show_window:
        return
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("没有显示器，只写出 ply", flush=True)
        return
    if display_path is not None:
        line_set = load_fitted_line_set(display_path)
    geometries = [cloud]
    if len(line_set.lines) > 0:
        geometries.append(line_set)
    if cameras:
        camera_set = o3d.geometry.LineSet()
        for pose in poses.values():
            camera_set += frustum_from_pose(pose, 0.12)
        geometries.append(camera_set)
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="line fit 3d", width=1280, height=800)
    for geom in geometries:
        vis.add_geometry(geom)
    option = vis.get_render_option()
    option.background_color = np.asarray((0.04, 0.04, 0.05))
    option.point_size = 3.5
    option.line_width = 3.0
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
