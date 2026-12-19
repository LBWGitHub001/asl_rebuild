"""增量把各视角二维弧区域关联到三维点云簇。

身份在三维簇 ``region3d`` 上。新观测用体素覆盖判定新增或合并；
一对多记合并冲突，同一视角两条分离弧对上同一簇记分割冲突。
增量只归档冲突；随后按视角对两条线投合并/分割票并改拓扑。
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ASL_pipeline.progress import track

VOXEL_M = 0.008
TAU_COVER = 0.6
TAU_SEP_M = 0.03
_PACK_BIAS = 1 << 20
# 打包体素的 26 邻域（含自身）。用加减避免再拆回 (i,j,k)。
_NEIGHBOR_SHIFTS = np.array(
    [
        dx + (dy << 21) + (dz << 42)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    ],
    dtype=np.int64,
)


def voxel_index(points: np.ndarray, voxel_m: float) -> np.ndarray:
    """把点量化成唯一体素下标，世界坐标直接 ``floor(p/h)``。

    Args:
        points: ``(N, 3)``。
        voxel_m: 体素边长，米。

    Returns:
        ``(M, 3)`` int32，无重复。空输入为 ``(0, 3)``。
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.int32)
    ijk = np.floor(pts / float(voxel_m)).astype(np.int32)
    return np.unique(ijk, axis=0)


def voxel_means(
    points: np.ndarray, voxel_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """每个体素保留落入其中的原始世界坐标均值，供显示用。

    关联仍用体素下标；点云不画格子中心。

    Args:
        points: ``(N, 3)`` 抬点世界坐标。
        voxel_m: 体素边长，米。

    Returns:
        唯一体素 ``(M, 3)`` int32，以及对应均值 ``(M, 3)``。
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] == 0:
        return (
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.float64),
        )
    ijk_all = np.floor(pts / float(voxel_m)).astype(np.int32)
    ijk, inverse = np.unique(ijk_all, axis=0, return_inverse=True)
    xyz = np.zeros((ijk.shape[0], 3), dtype=np.float64)
    counts = np.zeros(ijk.shape[0], dtype=np.int64)
    np.add.at(xyz, inverse, pts)
    np.add.at(counts, inverse, 1)
    xyz /= np.maximum(counts[:, None], 1)
    return ijk, xyz


def dilate_voxels(ijk: np.ndarray) -> np.ndarray:
    """26 邻域膨胀，减轻量化抖动。

    Args:
        ijk: ``(M, 3)`` 体素。

    Returns:
        膨胀后的唯一体素。
    """
    if ijk.shape[0] == 0:
        return ijk
    offs = np.array(
        [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        ],
        dtype=np.int32,
    )
    expanded = (ijk[:, None, :] + offs[None, :, :]).reshape(-1, 3)
    return np.unique(expanded, axis=0)


def pack_voxels(ijk: np.ndarray) -> np.ndarray:
    """把体素下标收成可求交的 int64。室内尺度足够。

    Args:
        ijk: ``(M, 3)``。

    Returns:
        ``(M,)`` int64。
    """
    if ijk.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    x = ijk[:, 0].astype(np.int64) + _PACK_BIAS
    y = ijk[:, 1].astype(np.int64) + _PACK_BIAS
    z = ijk[:, 2].astype(np.int64) + _PACK_BIAS
    return x + (y << 21) + (z << 42)


def cover_ratio(vx: np.ndarray, vy: np.ndarray, dilate_y: bool = True) -> float:
    """``|Vx ∩ dilate(Vy)| / |Vx|``。``Vx`` 空则为 0。

    Args:
        vx: X 的体素。
        vy: Y 的体素。
        dilate_y: 为真则膨胀 Y，允许差一体素仍算盖住。

    Returns:
        ``[0, 1]`` 覆盖比。
    """
    if vx.shape[0] == 0:
        return 0.0
    y_use = dilate_voxels(vy) if dilate_y else vy
    if y_use.shape[0] == 0:
        return 0.0
    inter = np.intersect1d(pack_voxels(vx), pack_voxels(y_use))
    return float(inter.size) / float(vx.shape[0])


def associated(cover_n_c: float, cover_c_n: float, tau: float) -> bool:
    """新观测与已有簇是否有包含关系。

    Args:
        cover_n_c: ``cover(N, C)``。
        cover_c_n: ``cover(C, N)``。
        tau: 覆盖阈值。

    Returns:
        任一侧达到阈值则为真。
    """
    return cover_n_c >= float(tau) or cover_c_n >= float(tau)


def dilate_packed_set(support: set[int]) -> set[int]:
    """对打包体素做 26 邻域膨胀，填上差一体素的采样空隙。

    Args:
        support: 已有簇打包键。

    Returns:
        膨胀后的打包键。空输入仍为空。
    """
    if not support:
        return set()
    out = set(support)
    for val in support:
        for shift in _NEIGHBOR_SHIFTS.tolist():
            out.add(val + int(shift))
    return out


def _touch_support(packed: np.ndarray, support: set[int]) -> list[int]:
    """观测体素落到支撑上的支撑体素（含差一体素）。"""
    hits: list[int] = []
    for raw in packed.tolist():
        center = int(raw)
        for shift in _NEIGHBOR_SHIFTS.tolist():
            cand = center + int(shift)
            if cand in support:
                hits.append(cand)
                break
    return hits


def voxels_connected(
    src: np.ndarray, dst: np.ndarray, support: np.ndarray
) -> bool:
    """``src`` 能否沿 ``support`` 的 26 邻域走到 ``dst``。

    用来区分「同一长支撑上的两段截断」和「已有簇里本来就断开的两块」。
    只在支撑把两端连起来时才算同一结构。

    Args:
        src: 起点体素。
        dst: 终点体素。
        support: 已有簇体素；不必预先膨胀。

    Returns:
        两端都能碰到支撑且支撑内连通则为真。
    """
    if src.shape[0] == 0 or dst.shape[0] == 0 or support.shape[0] == 0:
        return False
    return voxels_connected_packed(
        pack_voxels(src),
        pack_voxels(dst),
        dilate_packed_set(set(pack_voxels(support).tolist())),
    )


def voxels_connected_packed(
    src_packed: np.ndarray, dst_packed: np.ndarray, support: set[int]
) -> bool:
    """打包体素版连通：在 ``support`` 集合上做 26 邻域搜索。

    Args:
        src_packed: 起点打包键。
        dst_packed: 终点打包键。
        support: 已有簇打包键。

    Returns:
        两端都能碰到支撑且支撑内连通则为真。
    """
    if src_packed.size == 0 or dst_packed.size == 0 or not support:
        return False
    start = _touch_support(src_packed, support)
    goal = set(_touch_support(dst_packed, support))
    if not start or not goal:
        return False
    seen = set(start)
    queue = list(start)
    while queue:
        cur = queue.pop()
        if cur in goal:
            return True
        for shift in _NEIGHBOR_SHIFTS.tolist():
            nxt = cur + int(shift)
            if nxt in support and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


def min_set_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """两组点的最近距离。任一侧为空则为 inf。

    点数多时各抽 256 个，避免 O(NM) 爆掉。

    Args:
        points_a: ``(Na, 3)``。
        points_b: ``(Nb, 3)``。

    Returns:
        米。
    """
    a = np.asarray(points_a, dtype=np.float64)
    b = np.asarray(points_b, dtype=np.float64)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return float("inf")
    if a.shape[0] > 256:
        a = a[np.linspace(0, a.shape[0] - 1, 256).astype(np.int64)]
    if b.shape[0] > 256:
        b = b[np.linspace(0, b.shape[0] - 1, 256).astype(np.int64)]
    delta = a[:, None, :] - b[None, :, :]
    dist2 = np.sum(delta * delta, axis=2)
    return float(np.sqrt(dist2.min()))


def observations_from_lift(lift: dict) -> list[dict]:
    """按本帧 ``local_id`` 切开抬起点。

    Args:
        lift: ``u, v, xyz, local_id``。

    Returns:
        每个局部组一份 ``local_id, u, v, xyz``。
    """
    local = np.asarray(lift["local_id"], dtype=np.int32)
    xyz = np.asarray(lift["xyz"], dtype=np.float64)
    u_px = np.asarray(lift["u"], dtype=np.int32)
    v_px = np.asarray(lift["v"], dtype=np.int32)
    rows = []
    if local.size == 0:
        return rows
    for gid in np.unique(local):
        if int(gid) < 0:
            continue
        mask = local == gid
        pts = xyz[mask]
        if pts.shape[0] == 0:
            continue
        rows.append(
            {
                "local_id": int(gid),
                "u": u_px[mask],
                "v": v_px[mask],
                "xyz": pts,
            }
        )
    return rows


def _cover_n_of_c(packed_n: np.ndarray, packed_c: np.ndarray) -> float:
    """``cover(N, C)``：N 的体素是否落在 C 的 26 邻域里。

    只扫新观测，不膨胀已有簇。N 或 C 空则为 0。
    """
    if packed_n.size == 0 or packed_c.size == 0:
        return 0.0
    neigh = packed_n[:, None] + _NEIGHBOR_SHIFTS[None, :]
    return float(np.isin(neigh, packed_c).any(axis=1).mean())


def _cover_c_of_n(packed_c: np.ndarray, packed_n: np.ndarray) -> float:
    """``cover(C, N)``：已有簇有多少落在新观测的膨胀支撑里。

    只膨胀较小的新观测。任一侧空则为 0。
    """
    if packed_c.size == 0 or packed_n.size == 0:
        return 0.0
    dilated_n = np.unique(
        (packed_n[:, None] + _NEIGHBOR_SHIFTS[None, :]).ravel()
    )
    return float(np.intersect1d(packed_c, dilated_n).size) / float(
        packed_c.size
    )


def _bounds(packed):
    """拆出 21 位无符号体素坐标。两侧偏置相同，比较间距无需减偏置。"""
    if not packed.size:
        return None
    xyz = (packed[:, None] >> np.array([0, 21, 42])) & ((1 << 21) - 1)
    return (*xyz.min(0).tolist(), *xyz.max(0).tolist())


def _overlap(a, b):
    """只排除在某一轴相隔超过一个体素的组合，保留 26 邻域接触。"""
    if a is None or b is None:
        return False
    return not (
        a[0] > b[3] + 1
        or b[0] > a[3] + 1
        or a[1] > b[4] + 1
        or b[1] > a[4] + 1
        or a[2] > b[5] + 1
        or b[2] > a[5] + 1
    )


def _cover_table(
    packed_n: np.ndarray,
    clusters: list[dict],
    tau: float,
) -> tuple[list[int], dict[int, dict]]:
    """对新观测算出与每个已有簇的覆盖及关联集。

    Args:
        packed_n: 新观测已打包的唯一体素。
        clusters: 含缓存 ``packed`` 的簇。
        tau: 覆盖阈值。

    Returns:
        关联簇号列表，以及每簇 ``cover_n_c, cover_c_n, assoc``。
    """
    assoc_ids: list[int] = []
    detail: dict[int, dict] = {}
    if packed_n.size == 0:
        dilated_n = packed_n
    else:
        dilated_n = np.unique(
            (packed_n[:, None] + _NEIGHBOR_SHIFTS[None, :]).ravel()
        )
    bounds = _bounds(packed_n)
    for cluster in clusters:
        cid = int(cluster["id"])
        packed_c = cluster["packed"]
        if tau > 0 and not _overlap(bounds, cluster["bounds"]):
            detail[cid] = dict(cover_n_c=0.0, cover_c_n=0.0, assoc=False)
            continue
        c_nc = _cover_n_of_c(packed_n, packed_c)
        if packed_c.size == 0 or dilated_n.size == 0:
            c_cn = 0.0
        else:
            c_cn = float(np.intersect1d(packed_c, dilated_n).size) / float(
                packed_c.size
            )
        is_assoc = associated(c_nc, c_cn, tau)
        detail[cid] = {
            "cover_n_c": c_nc,
            "cover_c_n": c_cn,
            "assoc": is_assoc,
        }
        if is_assoc:
            assoc_ids.append(cid)
    return assoc_ids, detail


def empty_state() -> dict:
    """空的增量状态。

    Returns:
        ``clusters, lookup, conflicts, next_id``。
    """
    return {
        "clusters": [],
        "lookup": {},
        "conflicts": [],
        "next_id": 0,
        "voxel_m": VOXEL_M,
    }


def _bind(state: dict, stem: str, local_id: int, region3d: int) -> None:
    """把确定对应写入双向表。"""
    state["lookup"][(stem, int(local_id))] = int(region3d)


def _cluster_from_points(cid: int, points: np.ndarray, voxel_m: float) -> dict:
    """一簇一体素一点：点用原始世界坐标均值，关联用体素键。"""
    ijk, xyz = voxel_means(points, voxel_m)
    if ijk.shape[0] == 0:
        packed = np.zeros((0,), dtype=np.int64)
        packed_set: set[int] = set()
    else:
        packed = pack_voxels(ijk)
        packed_set = set(int(v) for v in packed.tolist())
    return {
        "id": int(cid),
        "points": xyz,
        "voxels": ijk,
        "packed": packed,
        "packed_set": packed_set,
        "bounds": _bounds(packed),
        "voxel_m": float(voxel_m),
    }


def _add_cluster(state: dict, points: np.ndarray, voxel_m: float) -> int:
    """新建三维簇，返回编号。"""
    cid = int(state["next_id"])
    state["next_id"] = cid + 1
    state["clusters"].append(_cluster_from_points(cid, points, voxel_m))
    return cid


def _merge_into(
    state: dict, region3d: int, points: np.ndarray, voxel_m: float
) -> None:
    """把新体素并进已有簇，已有支撑不变的部分不重复存。"""
    for cluster in state["clusters"]:
        if int(cluster["id"]) != int(region3d):
            continue
        extra, extra_xyz = voxel_means(points, voxel_m)
        if extra.shape[0] == 0:
            return
        extra_p = pack_voxels(extra)
        old = cluster["packed_set"]
        keep = np.array(
            [int(v) not in old for v in extra_p.tolist()], dtype=bool
        )
        if not np.any(keep):
            return
        added = extra[keep]
        added_xyz = extra_xyz[keep]
        added_p = extra_p[keep]
        cluster["voxels"] = np.vstack((cluster["voxels"], added))
        cluster["points"] = np.vstack((cluster["points"], added_xyz))
        cluster["packed"] = np.concatenate((cluster["packed"], added_p))
        cluster["bounds"] = _bounds(cluster["packed"])
        cluster["packed_set"].update(int(v) for v in added_p.tolist())
        return


def seed_view(state: dict, stem: str, lift: dict) -> None:
    """初始视角：每个二维组单独成一个三维簇。

    Args:
        state: ``empty_state()``。
        stem: 帧名。
        lift: 该帧抬点。
    """
    voxel_m = float(state.get("voxel_m", VOXEL_M))
    for obs in observations_from_lift(lift):
        cid = _add_cluster(state, obs["xyz"], voxel_m)
        _bind(state, stem, obs["local_id"], cid)


def ingest_view(
    state: dict,
    stem: str,
    lift: dict,
    tau: float,
    voxel_m: float,
    tau_sep: float,
) -> None:
    """增量引入一视角。冲突只记账，不改簇的分合。

    先找分割冲突（同一已有簇被两条分离新弧同时对上），这些观测
    既不合并也不新建。其余观测：关联集空则新增，恰一个则合并，
    不少于两个则记合并冲突。

    Args:
        state: 已有簇和表。
        stem: 新视角帧名。
        lift: 该帧抬点。
        tau: 覆盖阈值。
        voxel_m: 体素边长。
        tau_sep: 分割冲突的三维间距下限，米。
    """
    observations = observations_from_lift(lift)
    scored = []
    for obs in observations:
        voxels = voxel_index(obs["xyz"], voxel_m)
        packed = pack_voxels(voxels)
        assoc_ids, detail = _cover_table(packed, state["clusters"], tau)
        scored.append(
            {
                "obs": obs,
                "voxels": voxels,
                "packed": packed,
                "assoc": assoc_ids,
                "detail": detail,
            }
        )

    split_local: set[int] = set()
    by_single: dict[int, list[dict]] = {}
    for row in scored:
        if len(row["assoc"]) != 1:
            continue
        cid = int(row["assoc"][0])
        by_single.setdefault(cid, []).append(row)
    for cid, rows in by_single.items():
        if len(rows) < 2:
            continue
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                dist = min_set_distance(
                    rows[i]["obs"]["xyz"], rows[j]["obs"]["xyz"]
                )
                if dist < float(tau_sep):
                    continue
                cluster = next(
                    (
                        item
                        for item in state["clusters"]
                        if int(item["id"]) == int(cid)
                    ),
                    None,
                )
                if cluster is None:
                    continue
                # 已有簇把两段连上，视为同一条弧的截断，走合并。
                if voxels_connected_packed(
                    rows[i]["packed"],
                    rows[j]["packed"],
                    dilate_packed_set(cluster["packed_set"]),
                ):
                    continue
                local_a = int(rows[i]["obs"]["local_id"])
                local_b = int(rows[j]["obs"]["local_id"])
                split_local.add(local_a)
                split_local.add(local_b)
                state["conflicts"].append(
                    {
                        "type": "split",
                        "stem": stem,
                        "local_ids": sorted([local_a, local_b]),
                        "region3d": [int(cid)],
                        "distance": dist,
                        "cover": {
                            str(local_a): {
                                "cover_n_c": rows[i]["detail"][cid][
                                    "cover_n_c"
                                ],
                                "cover_c_n": rows[i]["detail"][cid][
                                    "cover_c_n"
                                ],
                            },
                            str(local_b): {
                                "cover_n_c": rows[j]["detail"][cid][
                                    "cover_n_c"
                                ],
                                "cover_c_n": rows[j]["detail"][cid][
                                    "cover_c_n"
                                ],
                            },
                        },
                        "verified_3d": True,
                    }
                )

    for row in scored:
        local_id = int(row["obs"]["local_id"])
        assoc_ids = [int(v) for v in row["assoc"]]
        if local_id in split_local:
            continue
        if len(assoc_ids) == 0:
            cid = _add_cluster(state, row["obs"]["xyz"], voxel_m)
            _bind(state, stem, local_id, cid)
            continue
        if len(assoc_ids) == 1:
            cid = assoc_ids[0]
            _merge_into(state, cid, row["obs"]["xyz"], voxel_m)
            _bind(state, stem, local_id, cid)
            continue
        covers = {
            str(cid): {
                "cover_n_c": row["detail"][cid]["cover_n_c"],
                "cover_c_n": row["detail"][cid]["cover_c_n"],
            }
            for cid in assoc_ids
        }
        state["conflicts"].append(
            {
                "type": "merge",
                "stem": stem,
                "local_id": local_id,
                "region3d": assoc_ids,
                "cover": covers,
                "verified_3d": True,
            }
        )


def run_incremental(
    frames: list[dict],
    lifts: dict[str, dict],
    tau: float = TAU_COVER,
    voxel_m: float = VOXEL_M,
    tau_sep: float = TAU_SEP_M,
) -> dict:
    """按 ``frames`` 已有顺序增量关联。

    Args:
        frames: 已排序的成员帧，第一帧做种子。
        lifts: stem 到抬点。
        tau: 覆盖阈值。
        voxel_m: 体素边长。
        tau_sep: 分割间距。

    Returns:
        增量状态。无帧则为空状态。
    """
    state = empty_state()
    state["voxel_m"] = float(voxel_m)
    if not frames:
        return state
    seed = frames[0]
    seed_view(state, seed["stem"], lifts[seed["stem"]])
    n_rest = len(frames) - 1
    print(
        f"assoc seed={seed['stem']} clusters={len(state['clusters'])} "
        f"remaining={n_rest}",
        flush=True,
    )
    rest = frames[1:]
    for frame in track(rest, "增量关联", total=n_rest):
        ingest_view(
            state, frame["stem"], lifts[frame["stem"]], tau, voxel_m, tau_sep
        )
    print(
        f"assoc ingested clusters={len(state['clusters'])} "
        f"lookup={len(state['lookup'])} "
        f"conflicts={len(state['conflicts'])}",
        flush=True,
    )
    return state


def _cluster_by_id(state: dict, region3d: int) -> dict | None:
    """按编号取簇。"""
    for cluster in state["clusters"]:
        if int(cluster["id"]) == int(region3d):
            return cluster
    return None


def _obs_rows(lift: dict, voxel_m: float) -> list[dict]:
    """一帧观测带上打包体素。"""
    rows = []
    for obs in observations_from_lift(lift):
        packed = pack_voxels(voxel_index(obs["xyz"], voxel_m))
        rows.append({**obs, "packed": packed})
    return rows


def _line_associated(
    packed_n: np.ndarray, packed_line: np.ndarray, tau: float
) -> bool:
    """观测与一条线的体素是否达到覆盖关联。"""
    if packed_n.size == 0 or packed_line.size == 0:
        return False
    c_nc = _cover_n_of_c(packed_n, packed_line)
    dilated_n = np.unique(
        (packed_n[:, None] + _NEIGHBOR_SHIFTS[None, :]).ravel()
    )
    c_cn = float(np.intersect1d(packed_line, dilated_n).size) / float(
        packed_line.size
    )
    return associated(c_nc, c_cn, tau)


def view_vote_two_lines(
    rows: list[dict],
    packed_a: np.ndarray,
    packed_b: np.ndarray,
    tau: float,
    tau_sep: float,
) -> str | None:
    """一个视角对两条线投合并、分割或弃权。

    Args:
        rows: 该帧观测，含 ``xyz`` ``packed``。
        packed_a: 第一条线的打包体素。
        packed_b: 第二条线的打包体素。
        tau: 覆盖阈值。
        tau_sep: 分割间距，米。

    Returns:
        ``merge`` / ``split`` / ``None``（弃权）。
    """
    return _vote_hits(
        rows,
        [_line_associated(row["packed"], packed_a, tau) for row in rows],
        [_line_associated(row["packed"], packed_b, tau) for row in rows],
        tau_sep,
    )


def _vote_hits(rows, hits_a, hits_b, tau_sep):
    """据两个候选各自的关联结果投票，保留原有的合并优先和间距规则。"""
    both = []
    only_a = []
    only_b = []
    for row, hit_a, hit_b in zip(rows, hits_a, hits_b, strict=True):
        if hit_a and hit_b:
            both.append(row)
        elif hit_a:
            only_a.append(row)
        elif hit_b:
            only_b.append(row)
    if both:
        return "merge"
    if only_a and only_b:
        for left in only_a:
            for right in only_b:
                if min_set_distance(left["xyz"], right["xyz"]) >= float(
                    tau_sep
                ):
                    return "split"
    return None


def _tally_votes(ballots: list[dict]) -> tuple[int, int, str]:
    """合并票多于分割票则为 merge，平票或分割更多则为 split。"""
    n_merge = sum(1 for row in ballots if row["vote"] == "merge")
    n_split = sum(1 for row in ballots if row["vote"] == "split")
    decision = "merge" if n_merge > n_split else "split"
    return n_merge, n_split, decision


class _UnionFind:
    """按编号并到较小根。"""

    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, item: int) -> int:
        node = int(item)
        if node not in self.parent:
            self.parent[node] = node
        if self.parent[node] != node:
            self.parent[node] = self.find(self.parent[node])
        return self.parent[node]

    def union(self, left: int, right: int) -> None:
        root_a = self.find(left)
        root_b = self.find(right)
        if root_a == root_b:
            return
        keep, drop = (root_a, root_b) if root_a < root_b else (root_b, root_a)
        self.parent[drop] = keep


def _nearest_part_mask(
    points: np.ndarray, pts_a: np.ndarray, pts_b: np.ndarray
) -> np.ndarray:
    """每个点是否更靠近 A。距离相同归 A。"""
    pts = np.asarray(points, dtype=np.float64)
    a_ref = np.asarray(pts_a, dtype=np.float64)
    b_ref = np.asarray(pts_b, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    if a_ref.shape[0] == 0:
        return np.zeros(pts.shape[0], dtype=bool)
    if b_ref.shape[0] == 0:
        return np.ones(pts.shape[0], dtype=bool)
    if a_ref.shape[0] > 256:
        a_ref = a_ref[np.linspace(0, a_ref.shape[0] - 1, 256).astype(np.int64)]
    if b_ref.shape[0] > 256:
        b_ref = b_ref[np.linspace(0, b_ref.shape[0] - 1, 256).astype(np.int64)]
    dist_a = np.sqrt(
        np.sum((pts[:, None, :] - a_ref[None, :, :]) ** 2, axis=2)
    ).min(axis=1)
    dist_b = np.sqrt(
        np.sum((pts[:, None, :] - b_ref[None, :, :]) ** 2, axis=2)
    ).min(axis=1)
    return dist_a <= dist_b


def _absorb_cluster(
    state: dict, keep_id: int, drop_id: int, voxel_m: float
) -> None:
    """把 ``drop_id`` 并进小号簇，并改 lookup。"""
    if int(keep_id) == int(drop_id):
        return
    dropped = _cluster_by_id(state, drop_id)
    if dropped is None:
        return
    _merge_into(state, keep_id, dropped["points"], voxel_m)
    state["clusters"] = [
        row for row in state["clusters"] if int(row["id"]) != int(drop_id)
    ]
    remap = {}
    for key, cid in state["lookup"].items():
        remap[key] = keep_id if int(cid) == int(drop_id) else cid
    state["lookup"] = remap


def _split_cluster(
    state: dict,
    cid: int,
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    voxel_m: float,
) -> int:
    """按两段支撑切开簇，B 段变成新编号。返回新簇号。"""
    cluster = _cluster_by_id(state, cid)
    new_id = int(state["next_id"])
    state["next_id"] = new_id + 1
    if cluster is None or cluster["points"].shape[0] == 0:
        state["clusters"].append(_cluster_from_points(new_id, pts_b, voxel_m))
        return new_id
    keep_a = _nearest_part_mask(cluster["points"], pts_a, pts_b)
    pts_keep = cluster["points"][keep_a]
    pts_move = cluster["points"][~keep_a]
    if pts_keep.shape[0] == 0:
        pts_keep = pts_a
    if pts_move.shape[0] == 0:
        pts_move = pts_b
    rebuilt = _cluster_from_points(int(cid), pts_keep, voxel_m)
    cluster.update(rebuilt)
    cluster["id"] = int(cid)
    state["clusters"].append(_cluster_from_points(new_id, pts_move, voxel_m))
    return new_id


def _collect_ballots(
    state: dict,
    view_rows: dict[str, list[dict]],
    tau: float,
    tau_sep: float,
) -> dict[tuple, dict]:
    """对冲突里每对线收集全局视角票。"""
    stems = list(view_rows.keys())
    pending: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    for conflict in state["conflicts"]:
        if conflict["type"] == "merge":
            ids = sorted(int(v) for v in conflict["region3d"])
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    key = ("merge", ids[i], ids[j])
                    if key in pending:
                        continue
                    ca = _cluster_by_id(state, ids[i])
                    cb = _cluster_by_id(state, ids[j])
                    if ca is None or cb is None:
                        continue
                    pending[key] = (ca["packed"], cb["packed"])
            continue
        if conflict["type"] != "split":
            continue
        stem = conflict["stem"]
        local_a, local_b = (int(v) for v in conflict["local_ids"])
        cid = int(conflict["region3d"][0])
        key = ("split", cid, stem, local_a, local_b)
        if key in pending:
            continue
        by_id = {int(row["local_id"]): row for row in view_rows.get(stem, [])}
        if local_a not in by_id or local_b not in by_id:
            continue
        pending[key] = (by_id[local_a]["packed"], by_id[local_b]["packed"])

    # 收票期间体素支撑固定。同一条线可能出现在多对冲突里，每帧只算一次。
    boxes = {
        stem: [_bounds(row["packed"]) for row in rows]
        for stem, rows in view_rows.items()
    }
    cache = {}

    def hits(line):
        """缓存只在本轮投票中有效，pending 持有所有数组的引用。"""
        key = id(line)
        if key not in cache:
            box = _bounds(line)
            cache[key] = {
                stem: [
                    (tau <= 0 or _overlap(box, bounds))
                    and _line_associated(row["packed"], line, tau)
                    for row, bounds in zip(rows, boxes[stem], strict=True)
                ]
                for stem, rows in view_rows.items()
            }
        return cache[key]

    n_pair = len(pending)
    print(f"adjudicate vote pairs={n_pair} views={len(stems)}", flush=True)
    ballots: dict[tuple, dict] = {}
    for index, (key, (packed_a, packed_b)) in enumerate(pending.items(), 1):
        votes = []
        hits_a, hits_b = hits(packed_a), hits(packed_b)
        for stem in stems:
            vote = _vote_hits(
                view_rows[stem], hits_a[stem], hits_b[stem], tau_sep
            )
            if vote is None:
                continue
            votes.append({"stem": stem, "vote": vote})
        n_merge, n_split, decision = _tally_votes(votes)
        ballots[key] = {
            "key": key,
            "merge_votes": n_merge,
            "split_votes": n_split,
            "decision": decision,
            "ballots": votes,
        }
        print(
            f"adjudicate vote {index}/{n_pair} {key} "
            f"merge={n_merge} split={n_split} decision={decision}",
            flush=True,
        )
    return ballots


def adjudicate_and_regroup(
    state: dict,
    lifts: dict[str, dict] | None = None,
    tau: float = TAU_COVER,
    voxel_m: float = VOXEL_M,
    tau_sep: float = TAU_SEP_M,
) -> dict:
    """按视角投票裁决冲突，先切开再按并查集合并。

    每对线：合并票多于分割票则 merge，否则（含平票）split。
    ``lifts`` 为空或没有冲突时不改拓扑。

    Args:
        state: ``run_incremental`` 的结果，就地修改。
        lifts: stem 到抬点；缺省则不裁决。
        tau: 覆盖阈值。
        voxel_m: 体素边长。
        tau_sep: 分割间距。

    Returns:
        同一 ``state``。
    """
    if not lifts or not state["conflicts"]:
        return state
    voxel_m = float(state.get("voxel_m", voxel_m))
    n_view = len(lifts)
    print(
        f"adjudicate conflicts={len(state['conflicts'])} views={n_view}",
        flush=True,
    )
    view_rows = {}
    for stem, lift in track(lifts.items(), "裁决打包", total=n_view):
        view_rows[stem] = _obs_rows(lift, voxel_m)
    pair_ballots = _collect_ballots(state, view_rows, tau, tau_sep)

    for conflict in state["conflicts"]:
        if conflict["type"] == "merge":
            ids = sorted(int(v) for v in conflict["region3d"])
            pair_rows = []
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    item = pair_ballots.get(("merge", ids[i], ids[j]))
                    if item is None:
                        continue
                    pair_rows.append(
                        {
                            "region3d": [ids[i], ids[j]],
                            "merge_votes": item["merge_votes"],
                            "split_votes": item["split_votes"],
                            "decision": item["decision"],
                            "ballots": item["ballots"],
                        }
                    )
            conflict["pairs"] = pair_rows
            n_merge = sum(int(row["merge_votes"]) for row in pair_rows)
            n_split = sum(int(row["split_votes"]) for row in pair_rows)
            conflict["merge_votes"] = n_merge
            conflict["split_votes"] = n_split
            if pair_rows and all(
                row["decision"] == "merge" for row in pair_rows
            ):
                conflict["decision"] = "merge"
            else:
                conflict["decision"] = "split"
            continue
        local_a, local_b = (int(v) for v in conflict["local_ids"])
        cid = int(conflict["region3d"][0])
        item = pair_ballots.get(
            ("split", cid, conflict["stem"], local_a, local_b)
        )
        if item is None:
            conflict["merge_votes"] = 0
            conflict["split_votes"] = 0
            conflict["decision"] = "split"
            conflict["ballots"] = []
            continue
        conflict["merge_votes"] = item["merge_votes"]
        conflict["split_votes"] = item["split_votes"]
        conflict["decision"] = item["decision"]
        conflict["ballots"] = item["ballots"]

    already_split: dict[int, tuple[int, int]] = {}
    for conflict in state["conflicts"]:
        if conflict["type"] != "split" or conflict.get("decision") != "split":
            continue
        stem = conflict["stem"]
        local_a, local_b = (int(v) for v in conflict["local_ids"])
        cid = int(conflict["region3d"][0])
        by_id = {int(row["local_id"]): row for row in view_rows.get(stem, [])}
        if local_a not in by_id or local_b not in by_id:
            continue
        if cid in already_split:
            id_a, id_b = already_split[cid]
            ca = _cluster_by_id(state, id_a)
            cb = _cluster_by_id(state, id_b)
            pts_a = ca["points"] if ca is not None else by_id[local_a]["xyz"]
            pts_b = cb["points"] if cb is not None else by_id[local_b]["xyz"]
            for local_id, obs in (
                (local_a, by_id[local_a]),
                (local_b, by_id[local_b]),
            ):
                mean = np.mean(obs["xyz"], axis=0, keepdims=True)
                nearer_a = _nearest_part_mask(mean, pts_a, pts_b)
                bind_id = id_a if nearer_a[0] else id_b
                _merge_into(state, bind_id, obs["xyz"], voxel_m)
                _bind(state, stem, local_id, bind_id)
            conflict["split_to"] = [id_a, id_b]
            continue
        new_id = _split_cluster(
            state,
            cid,
            by_id[local_a]["xyz"],
            by_id[local_b]["xyz"],
            voxel_m,
        )
        _bind(state, stem, local_a, cid)
        _bind(state, stem, local_b, new_id)
        already_split[cid] = (cid, new_id)
        conflict["split_to"] = [cid, new_id]

    for conflict in state["conflicts"]:
        if conflict["type"] != "split" or conflict.get("decision") != "merge":
            continue
        stem = conflict["stem"]
        local_a, local_b = (int(v) for v in conflict["local_ids"])
        cid = int(conflict["region3d"][0])
        by_id = {int(row["local_id"]): row for row in view_rows.get(stem, [])}
        if local_a in by_id:
            _merge_into(state, cid, by_id[local_a]["xyz"], voxel_m)
            _bind(state, stem, local_a, cid)
        if local_b in by_id:
            _merge_into(state, cid, by_id[local_b]["xyz"], voxel_m)
            _bind(state, stem, local_b, cid)

    uf = _UnionFind()
    for conflict in state["conflicts"]:
        if conflict["type"] != "merge":
            continue
        for pair in conflict.get("pairs") or []:
            if pair["decision"] != "merge":
                continue
            left, right = (int(v) for v in pair["region3d"])
            uf.union(left, right)
        if conflict.get("decision") == "merge":
            stem = conflict["stem"]
            local_id = int(conflict["local_id"])
            ids = [int(v) for v in conflict["region3d"]]
            if ids:
                _bind(state, stem, local_id, uf.find(ids[0]))

    roots = {}
    for cluster in list(state["clusters"]):
        cid = int(cluster["id"])
        root = uf.find(cid)
        roots[cid] = root
    for cid, root in roots.items():
        if cid != root:
            _absorb_cluster(state, root, cid, voxel_m)
    remap = {}
    for key, cid in state["lookup"].items():
        remap[key] = roots.get(int(cid), int(cid))
        remap[key] = uf.find(remap[key])
    state["lookup"] = remap
    n_merge_dec = sum(
        1 for row in state["conflicts"] if row.get("decision") == "merge"
    )
    n_split_dec = sum(
        1 for row in state["conflicts"] if row.get("decision") == "split"
    )
    print(
        f"adjudicate done decision_merge={n_merge_dec} "
        f"decision_split={n_split_dec} "
        f"clusters={len(state['clusters'])} "
        f"lookup={len(state['lookup'])}",
        flush=True,
    )
    return state


def lookup_payload(state: dict) -> dict:
    """双向表写成可 JSON 的字典。

    Args:
        state: 增量状态。

    Returns:
        ``to_3d`` 与 ``to_2d``。
    """
    to_3d = {
        f"{stem}|{local_id}": int(cid)
        for (stem, local_id), cid in state["lookup"].items()
    }
    to_2d: dict[str, list[dict]] = {}
    for (stem, local_id), cid in state["lookup"].items():
        to_2d.setdefault(str(int(cid)), []).append(
            {"stem": stem, "local_id": int(local_id)}
        )
    return {"to_3d": to_3d, "to_2d": to_2d}


def stacked_points(state: dict) -> tuple[np.ndarray, np.ndarray]:
    """把所有簇点堆成 ``xyz`` 和 ``region3d``。

    Args:
        state: 增量状态。

    Returns:
        ``(N, 3)`` 与 ``(N,)``。
    """
    chunks = []
    labels = []
    for cluster in state["clusters"]:
        pts = np.asarray(cluster["points"], dtype=np.float64)
        if pts.shape[0] == 0:
            continue
        chunks.append(pts)
        labels.append(np.full(pts.shape[0], int(cluster["id"]), dtype=np.int32))
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(
            (0,), dtype=np.int32
        )
    return np.vstack(chunks), np.concatenate(labels)


def region_color(region3d: int, n_cluster: int) -> tuple[int, int, int]:
    """按三维簇号生成 BGR。

    Args:
        region3d: 簇号。
        n_cluster: 簇数。

    Returns:
        OpenCV BGR。
    """
    hue = int(180.0 * (int(region3d) + 0.5) / max(int(n_cluster), 1)) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def paint_cluster_overlay(
    image: np.ndarray,
    group_map: np.ndarray,
    stem: str,
    lookup: dict[tuple[str, int], int],
    n_cluster: int,
) -> np.ndarray:
    """把已确定的 ``region3d`` 涂在原图 ASL 像素上。未入表的组保持暗。

    Args:
        image: BGR。
        group_map: ``(H, W)`` 本帧局部组号，非弧为 -1。
        stem: 帧名。
        lookup: ``(stem, local_id) -> region3d``。
        n_cluster: 着色用簇数。

    Returns:
        叠图。
    """
    canvas = image.copy()
    if group_map.shape[:2] != image.shape[:2]:
        return canvas
    gids = np.unique(group_map)
    for gid in gids.tolist():
        if int(gid) < 0:
            continue
        cid = lookup.get((stem, int(gid)))
        if cid is None:
            color = (40, 40, 40)
        else:
            color = region_color(int(cid), n_cluster)
        mask = group_map == gid
        canvas[mask] = (
            0.35 * canvas[mask].astype(np.float64)
            + 0.65 * np.asarray(color, dtype=np.float64)
        ).astype(np.uint8)
    return canvas


def write_assoc(
    out_dir: Path,
    state: dict,
    frames: list[dict],
    tau: float,
    voxel_m: float,
    tau_sep: float,
) -> None:
    """写出双向表、簇点、冲突记录和按簇着色的叠图。

    Args:
        out_dir: 导出目录。
        state: 增量结果。
        frames: 含 ``group_map`` 和 ``image`` 的帧。
        tau: 用过的覆盖阈值。
        voxel_m: 体素边长。
        tau_sep: 分割间距。
    """
    vis_dir = out_dir / "vis_cluster"
    vis_dir.mkdir(parents=True, exist_ok=True)
    xyz, region = stacked_points(state)
    np.savez(
        out_dir / "clusters.npz",
        xyz=xyz,
        region3d=region,
    )
    (out_dir / "lookup.json").write_text(
        json.dumps(lookup_payload(state), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    payload = {
        "tau_cover": float(tau),
        "voxel_m": float(voxel_m),
        "tau_sep": float(tau_sep),
        "n_clusters": len(state["clusters"]),
        "n_lookup": len(state["lookup"]),
        "n_conflicts": len(state["conflicts"]),
        "conflicts": state["conflicts"],
    }
    (out_dir / "conflicts.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    n_cluster = max(len(state["clusters"]), 1)
    for frame in track(frames, "写出簇叠图", total=len(frames)):
        vis = paint_cluster_overlay(
            frame["image"],
            frame["group_map"],
            frame["stem"],
            state["lookup"],
            n_cluster,
        )
        cv2.putText(
            vis,
            frame["stem"].replace(".color", ""),
            (8, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(vis_dir / f"{frame['stem']}.jpg"), vis)
