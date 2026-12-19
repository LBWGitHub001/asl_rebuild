"""逐簇用多视角距离场优化空间椭圆弧，按 I 对比优化前后。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ASL_pipeline import paths as pipeline
from ASL_pipeline.cache import input_digest, skip_if_cached, stamp, write_cache
from ASL_pipeline.parallel import add_jobs, ordered_map
from ASL_pipeline.progress import track
from ASL_pipeline.step05_association import assoc_arc_pixels as assoc
from ASL_pipeline.step06_fit.filter_features import add_options, final_file
from ASL_pipeline.step06_fit.fit_assoc_lines import load_fitted_line_set

BLUE = [0.18, 0.68, 1.0]
RED = [1.0, 0.32, 0.08]


def _ellipse(xy):
    """在中心化的平面坐标中解约束最小二乘，返回中心、轴向及半轴。"""
    scale = np.sqrt(np.mean(xy**2))
    x, y = (xy / scale).T
    quadratic = np.column_stack((x * x, x * y, y * y))
    linear = np.column_stack((x, y, np.ones_like(x)))
    if np.linalg.matrix_rank(np.column_stack((quadratic, linear))) < 5:
        raise ValueError("rank deficient")
    # 消去一次项与常数项，避免对奇异的六维约束矩阵求逆。
    transform = -np.linalg.lstsq(linear, quadratic, rcond=None)[0]
    reduced = quadratic + linear @ transform
    constraint = np.array([[0.0, 0.0, 2.0], [0.0, -1.0, 0.0], [2.0, 0.0, 0.0]])
    _, vectors = np.linalg.eig(np.linalg.solve(constraint, reduced.T @ reduced))
    for vec in vectors.T:
        if not np.isrealobj(np.real_if_close(vec)):
            continue
        vec = vec.real
        norm = vec @ constraint @ vec
        if norm <= 1e-12:
            continue
        # 归一化后满足 4AC-B²=1。统一符号使二次型正定。
        vec = vec * np.sign(vec[0]) / np.sqrt(norm)
        a, b, c = vec
        coeff = transform @ vec
        matrix = np.array([[a, b / 2], [b / 2, c]])
        center = np.linalg.solve(matrix, -coeff[:2] / 2)
        level = center @ matrix @ center - coeff[2]
        values, axes = np.linalg.eigh(matrix)
        if level > 0 and values[0] > 0:
            return center * scale, axes, scale * np.sqrt(level / values)
    raise ValueError("no real ellipse")


def _fit(points):
    """拟合正交最小二乘平面，在平面内拟合椭圆并恢复世界坐标。"""
    if len(points) < 5:
        raise ValueError("fewer than 5 points")
    origin = points.mean(axis=0)
    relative = points - origin
    _, s, basis = np.linalg.svd(relative, full_matrices=False)
    if s[1] <= 1e-10 * s[0]:
        raise ValueError("collinear")
    xy = relative @ basis[:2].T
    offset, rotation, radii = _ellipse(xy)
    center = origin + offset @ basis[:2]
    axes = rotation.T @ basis[:2]
    # 用归一化椭圆的参数角确定覆盖区间，跨过 2π 时允许终点超出一周。
    local = (xy - offset) @ rotation / radii
    angles = np.sort(np.arctan2(local[:, 1], local[:, 0]) % (2 * np.pi))
    gaps = np.diff(angles, append=angles[0] + 2 * np.pi)
    gap = int(gaps.argmax())
    start = angles[(gap + 1) % len(points)]
    end = start + 2 * np.pi - gaps[gap]
    t = np.linspace(start, end, 512)
    curve = center + (np.column_stack((np.cos(t), np.sin(t))) * radii) @ axes
    # 以同参数角对应点衡量三维偏差，并非到椭圆的最短距离。
    predicted = (
        center
        + (
            local
            / np.linalg.norm(local, axis=1, keepdims=True).clip(1e-15)
            * radii
        )
        @ axes
    )
    error = np.linalg.norm(points - predicted, axis=1)
    return dict(
        center_m=center.tolist(),
        axes=axes.tolist(),
        radii_m=radii.tolist(),
        normal=np.cross(*axes).tolist(),
        interval_rad=[float(start), float(end)],
        plane_rms_mm=float(1000 * s[2] / np.sqrt(len(points))),
        radial_rms_mm=float(1000 * np.sqrt(np.mean(error**2))),
    ), curve


def _observations(folder):
    """按关联时的组号和投票掩膜提取像素，同帧同簇的多个组共用距离场。"""
    mapping = json.loads((folder / "lookup.json").read_text(encoding="utf-8"))
    frames = defaultdict(lambda: defaultdict(list))
    for key, rid in mapping["to_3d"].items():
        stem, local = key.rsplit("|", 1)
        frames[stem][rid].append(int(local))
    views = defaultdict(list)
    for stem, groups in frames.items():
        labels = assoc.asl_group_map(
            stem, assoc.DEFAULT_ASL, assoc.DEFAULT_REGION_ROOT
        )
        if labels is None:
            raise FileNotFoundError(f"{stem} 缺少 ASL 组或 region.npy")
        votes = np.load(pipeline.VOTES / "all/votes" / f"{stem}.npy")
        y, x = np.nonzero(assoc.apply_vote_mask(labels, votes) >= 0)
        local = labels[y, x]
        pose = assoc.load_pose(stem, assoc.DEFAULT_ALIGN)
        projection = pose["K"] @ np.column_stack((pose["R"], pose["t"]))
        for rid, ids in groups.items():
            mask = np.isin(local, ids)
            if mask.any():
                views[rid].append(
                    (projection, np.column_stack((x[mask], y[mask])))
                )
    return views


def _seed_plane(points):
    """用确定性三点 RANSAC 找到 1 cm 内点集，再用正交最小二乘精化。"""
    if len(points) < 3:
        raise ValueError("fewer than 3 points")
    rng = np.random.default_rng(42)
    triples = points[rng.integers(len(points), size=(512, 3))]
    a, b, c = triples.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 1e-10
    if not valid.any():
        raise ValueError("collinear")
    normals = normals[valid] / norms[valid, None]
    distances = np.abs(points @ normals.T - (a[valid] * normals).sum(axis=1))
    support = distances <= 0.01
    mask = support[:, support.sum(axis=0).argmax()]
    for _ in range(2):
        origin = points[mask].mean(axis=0)
        _, s, basis = np.linalg.svd(points[mask] - origin, full_matrices=False)
        if len(s) < 3 or s[1] < 1e-9:
            raise ValueError("degenerate plane")
        mask = np.abs((points - origin) @ basis[2]) <= 0.01
        if mask.sum() < 3:
            raise ValueError("insufficient plane support")
    return origin, basis, points[mask]


def _plane(points, views):
    """用双向射线转移距离优化两个法向斜率和一个偏移，返回平面与交点。"""
    origin, basis, inliers = _seed_plane(points)
    normal = basis[2]
    radius = float(np.linalg.norm(inliers - origin, axis=1).max())
    meta = dict(
        origin=origin.tolist(),
        normal=normal.tolist(),
        inliers=len(inliers),
        radius_m=radius,
        status="ransac",
        pairs=0,
    )
    # 在初始平面附近筛选可见射线，排除掠射、相机背后及远离本簇的交点。
    rays = []
    tree = cKDTree(inliers)
    for camera, pixels in views:
        inverse = np.linalg.inv(camera[:, :3])
        center = -inverse @ camera[:, 3]
        directions = np.column_stack((pixels, np.ones(len(pixels)))) @ inverse.T
        den = directions @ normal
        depth = (
            (origin - center) @ normal / np.where(abs(den) > 0.08, den, np.nan)
        )
        keep = np.isfinite(depth) & (depth > 0)
        xyz = center + depth[keep, None] * directions[keep]
        near = tree.query(xyz)[0] < 0.04
        if near.any():
            rays.append(
                (camera, center, directions[keep][near], pixels[keep][near])
            )

    def update(delta):
        """以原点为旋转支点，避免世界坐标平移影响倾斜参数。"""
        n = normal + delta[:2] @ basis[:2]
        return origin + delta[2] * normal, n / np.linalg.norm(n)

    def lift(center, directions, o, n):
        """求正向交点，返回有效标识供固定长度残差惩罚无效射线。"""
        den = directions @ n
        z = (o - center) @ n / np.where(abs(den) > 1e-6, den, 1)
        return center + z[:, None] * directions, (z > 0) & (abs(den) > 0.03)

    # 每帧选择近、中、远基线邻居；双向均有共同支持才构成有效视角对。
    pairs = set()
    centers = np.array([row[1] for row in rays])
    for i, center in enumerate(centers):
        dist = np.linalg.norm(centers - center, axis=1)
        order = np.argsort(dist)
        order = order[dist[order] > 0.02]
        if len(order):
            for j in order[[0, len(order) // 2, -1]]:
                pairs.add(tuple(sorted((i, int(j)))))
    trees = [cKDTree(row[3]) for row in rays]
    blocks = []
    for i, j in sorted(pairs):
        both = []
        for src, dst in ((i, j), (j, i)):
            _, center, directions, _ = rays[src]
            camera = rays[dst][0]
            xyz, _ = lift(center, directions, origin, normal)
            q = xyz @ camera[:, :3].T + camera[:, 3]
            uv = q[:, :2] / q[:, 2:].clip(1e-6)
            valid = np.flatnonzero(
                (q[:, 2] > 0) & (trees[dst].query(uv)[0] < 6)
            )
            if len(valid) < 5:
                break
            selected = valid[np.linspace(0, len(valid) - 1, 24).astype(int)]
            both.append((center, directions[selected], camera, dst))
        if len(both) == 2:
            blocks.extend(both)
    o, n = origin, normal
    if blocks:
        # 用第三维分隔图像，批量查询连续欧氏距离场。查询坐标限制在
        # 目标包围框外 100 像素以内，避免越界或串到其他帧。
        targets = np.array([row[3] for row in blocks])
        cameras = np.array([row[2] for row in blocks])
        sources = np.array([row[0] for row in blocks])[:, None, :]
        directions = np.array([row[1] for row in blocks])
        limit = max(row[3].max() for row in rays) + 101
        spacing = 4 * limit
        data = np.vstack(
            [
                np.column_stack((p, np.full(len(p), i * spacing)))
                for i, (_, _, _, p) in enumerate(rays)
            ]
        )
        field = cKDTree(data)

        def error(delta):
            """固定共同观测采样；无效投影保持惩罚，不能靠移出视野降损。"""
            pos, axis = update(delta)
            den = directions @ axis
            t = ((pos - sources) @ axis) / np.where(abs(den) > 1e-6, den, 1)
            xyz = sources + t[:, :, None] * directions
            q = (
                xyz @ cameras[:, :, :3].transpose(0, 2, 1)
                + cameras[:, None, :, 3]
            )
            uv = q[:, :, :2] / q[:, :, 2:].clip(1e-6)
            query = np.empty_like(q)
            query[:, :, :2] = uv.clip(-100, limit)
            query[:, :, 2] = targets[:, None] * spacing
            d = field.query(query)[0]
            invalid = (t <= 0) | (abs(den) < 0.03) | (q[:, :, 2] <= 0)
            return np.where(invalid, 100, d).ravel()

        def objective(delta):
            """每个方向等权，给较弱约束的平面添加姿态和位置先验。"""
            d = error(delta)
            robust = d * np.sqrt(2 / (np.hypot(1, d / 2) + 1))
            return np.r_[robust / np.sqrt(d.size), delta * [2, 2, 20]]

        bounds = np.array([0.25, 0.25, 0.03])
        result = least_squares(
            objective, np.zeros(3), bounds=(-bounds, bounds), max_nfev=40
        )
        before = error(np.zeros(3)).mean()
        after = error(result.x).mean()
        if after < before:
            o, n = update(result.x)
            meta["status"] = "multiview"
        meta.update(
            pairs=len(blocks) // 2,
            initial_px=float(before),
            final_px=float(min(before, after)),
            converged=bool(result.success),
        )
    meta.update(
        final_origin=o.tolist(), final_normal=n.tolist(), views=len(rays)
    )
    lifted = []
    for _, center, directions, _ in rays:
        xyz, valid = lift(center, directions, o, n)
        lifted.extend(xyz[valid & (tree.query(xyz)[0] < 0.05)])
    return meta, np.asarray(lifted).reshape(-1, 3), inliers


def _plane_geometry(meta, xyz):
    """黄色为初始平面，绿色为最终平面，白点为最终射线交点。"""
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.paint_uniform_color([1, 1, 1])
    result = [cloud] if len(xyz) else []
    for prefix, color in [("", [1, 0.8, 0.1]), ("final_", [0.1, 1, 0.4])]:
        n = np.array(meta[prefix + "normal"])
        u = np.cross(n, np.eye(3)[abs(n).argmin()])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        grid = np.array(
            [
                [-1, -1],
                [1, -1],
                [1, 1],
                [-1, 1],
                [0, -1],
                [0, 1],
                [-1, 0],
                [1, 0],
            ]
        )
        corners = meta[prefix + "origin"] + meta["radius_m"] * grid @ np.array(
            [u, v]
        )
        lines = o3d.geometry.LineSet()
        lines.points = o3d.utility.Vector3dVector(corners)
        lines.lines = o3d.utility.Vector2iVector(
            [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [6, 7]]
        )
        lines.paint_uniform_color(color)
        result.append(lines)
    return result


def _fields(views, curve):
    """生成裁剪距离场和固定采样索引，避免优化时移出视野反而降低损失。"""
    cameras, indices, fields, origins = [], [], [], []
    for camera, pixels in views:
        projected = curve @ camera[:, :3].T + camera[:, 3]
        if projected[:, 2].min() <= 1e-5:
            continue
        uv = projected[:, :2] / projected[:, 2:]
        # 用观测像素最近的初始投影确定可见部分。等分位采样让每帧权重相同，
        # 避免缺失弧段和高分辨率视角支配目标函数。
        hits = np.unique(cKDTree(uv).query(pixels)[1])
        indices.append(
            hits[np.linspace(0, len(hits) - 1, 48).round().astype(int)]
        )
        origin = pixels.min(axis=0) - 16
        coords = pixels - origin
        width, height = coords.max(axis=0) + 17
        mask = np.ones((height, width), np.uint8)
        mask[coords[:, 1], coords[:, 0]] = 0
        fields.append(
            cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        )
        origins.append(origin)
        cameras.append(camera)
    return np.array(cameras), np.array(indices), fields, np.array(origins)


def _refine(params, curve, views, points):
    """联合优化中心、姿态和半轴。固定弧参数范围，防止单向距离使弧缩短。"""
    cameras, indices, fields, origins = _fields(views, curve)
    params["views"] = len(fields)
    if len(fields) < 2:
        params["refinement"] = "insufficient_views"
        return curve
    # 拼平距离场以向量化查询；每帧有自己的行宽、起始地址及边界。
    sizes = np.array([field.shape[::-1] for field in fields])[:, None, :]
    offsets = np.cumsum([0] + [f.size for f in fields[:-1]])[:, None]
    atlas = np.concatenate([f.ravel() for f in fields])
    center = np.array(params["center_m"])
    axes = np.array(params["axes"])
    radii = np.array(params["radii_m"])
    angles = np.linspace(*params["interval_rad"], len(curve))
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    samples = unit[indices]
    scale = max(radii[0], 1e-5)

    def decode(delta):
        """对数尺度保证半轴为正，旋转向量更新同时保持两轴正交。"""
        rotation = Rotation.from_rotvec(delta[3:6]).as_matrix()
        return (
            center + scale * delta[:3],
            axes @ rotation.T,
            radii * np.exp(delta[6:]),
        )

    def distance(delta):
        """双线性插值取得像素距离，裁剪框外追加越界距离和负深度惩罚。"""
        c, basis, r = decode(delta)
        world = c + (samples * r) @ basis
        proj = (
            world @ cameras[:, :, :3].transpose(0, 2, 1)
            + cameras[:, None, :, 3]
        )
        z = proj[:, :, 2]
        xy = (
            proj[:, :, :2] / np.maximum(z[:, :, None], 1e-5)
            - origins[:, None, :]
        )
        clipped = np.clip(xy, 0, sizes - 1.000001)
        ij = clipped.astype(np.int64)
        dx, dy = (clipped - ij).transpose(2, 0, 1)
        stride = sizes[:, :, 0]
        k = offsets + ij[:, :, 1] * stride + ij[:, :, 0]
        top = atlas[k] * (1 - dx) + atlas[k + 1] * dx
        bottom = atlas[k + stride] * (1 - dx) + atlas[k + stride + 1] * dx
        outside = np.linalg.norm(xy - clipped, axis=2)
        return (
            top * (1 - dy)
            + bottom * dy
            + outside
            + 1e4 * np.maximum(1e-5 - z, 0)
        )

    def residual(delta):
        """3 像素尺度的软 L1 损失，附加弱先验抑制小基线下的漂移。"""
        d = distance(delta).ravel()
        robust = d * np.sqrt(2 / (np.hypot(1, d / 3) + 1))
        return np.r_[robust / np.sqrt(d.size), 2 * delta]

    zero = np.zeros(8)
    result = least_squares(residual, zero, bounds=(-0.5, 0.5), max_nfev=60)
    before = distance(zero)
    after = distance(result.x)
    c, basis, r = decode(result.x)
    fitted = c + (unit * r) @ basis
    depth = fitted @ cameras[:, 2, :3].T + cameras[:, 2, 3]
    accept = after.mean() < before.mean() and depth.min() > 1e-5
    params.update(
        refinement="optimized" if accept else "kept_initial",
        initial_px=float(before.mean()),
        final_px=float(after.mean() if accept else before.mean()),
        evaluations=result.nfev,
        converged=bool(result.success),
    )
    if not accept:
        return curve
    params["initial"] = {
        key: params[key]
        for key in (
            "center_m",
            "axes",
            "radii_m",
            "normal",
            "plane_rms_mm",
            "radial_rms_mm",
        )
    }
    normal = np.cross(*basis)
    local = (points - c) @ basis.T / r
    reconstructed = (
        c
        + (local / np.linalg.norm(local, axis=1, keepdims=True).clip(1e-15) * r)
        @ basis
    )
    params.update(
        center_m=c.tolist(),
        axes=basis.tolist(),
        normal=normal.tolist(),
        radii_m=r.tolist(),
        plane_rms_mm=float(
            1000 * np.sqrt(np.mean(((points - c) @ normal) ** 2))
        ),
        radial_rms_mm=float(
            1000
            * np.sqrt(np.mean(np.sum((points - reconstructed) ** 2, axis=1)))
        ),
    )
    return fitted


def _medians(sample):
    """沿主轴分箱，返回平面原点、正交基和局部中位点。"""
    origin = sample.mean(0)
    axes = np.linalg.svd(sample - origin, full_matrices=False)[2][:2]
    xy = (sample - origin) @ axes.T
    x = xy[:, 0]
    labels = np.digitize(x, np.linspace(x.min(), x.max(), 25)[1:-1])
    mid = np.array(
        [np.median(xy[labels == i], axis=0) for i in np.unique(labels)]
    )
    return origin, axes, mid


def _center_ellipse(sample):
    """对主轴分箱中位点做约束椭圆拟合。"""
    origin, axes, mid = _medians(sample)
    return _fit(origin + mid @ axes)


def _angular_ellipse(sample):
    """以初始椭圆的参数角分箱，避免长弧的上下两侧被合成一条中线。"""
    model, _ = _fit(sample)
    coords = (
        (sample - model["center_m"])
        @ np.array(model["axes"]).T
        / model["radii_m"]
    )
    labels = np.floor(np.arctan2(coords[:, 1], coords[:, 0]) * 24 / np.pi)
    mid = [np.median(sample[labels == i], axis=0) for i in np.unique(labels)]
    return _fit(np.array(mid))


def _centerline(sample):
    """鲁棒圆弧初始化后允许两个半轴独立变化。"""
    origin, axes, mid = _medians(sample)
    if len(mid) < 3 or np.linalg.matrix_rank(mid - mid.mean(0)) < 2:
        raise ValueError("insufficient circle support")
    xy = (sample - origin) @ axes.T
    design = np.column_stack((2 * mid, np.ones(len(mid))))
    sol = np.linalg.lstsq(design, (mid**2).sum(1), rcond=None)[0]
    guess = np.r_[sol[:2], np.sqrt(sol[2] + sol[:2] @ sol[:2])]

    def residual(v):
        """以米为单位计算中位点到圆的有符号距离。"""
        return np.linalg.norm(mid - v[:2], axis=1) - v[2]

    v = least_squares(residual, guess, loss="soft_l1", f_scale=0.002).x
    center = origin + v[:2] @ axes
    angles = np.unwrap(np.arctan2(mid[:, 1] - v[1], mid[:, 0] - v[0]))
    # 中位点位于箱内，向两端各补半个箱宽，避免截短。
    pad = np.ptp(angles) / (2 * (len(mid) - 1))
    interval = [float(angles.min() - pad), float(angles.max() + pad)]
    t = np.linspace(*interval, 512)
    curve = center + v[2] * np.column_stack((np.cos(t), np.sin(t))) @ axes
    params = dict(
        center_m=center.tolist(),
        axes=axes.tolist(),
        normal=np.cross(*axes).tolist(),
        radii_m=[float(v[2])] * 2,
        interval_rad=interval,
        plane_rms_mm=float(1000 * np.std((sample - origin) @ np.cross(*axes))),
        radial_rms_mm=float(
            1000
            * np.sqrt(np.mean((np.linalg.norm(xy - v[:2], axis=1) - v[2]) ** 2))
        ),
    )
    return params, curve


METHODS = {
    "current": _fit,
    "circle": _centerline,
    "ellipse": _center_ellipse,
    "angular": _angular_ellipse,
}


def _samples(plane, hits, inliers):
    """按 4 mm 网格去重；交点或视角不足时沿用三维共面内点。"""
    sample = hits[
        np.unique(np.round(hits / 0.004), axis=0, return_index=True)[1]
    ]
    if len(sample) < 5 or plane["views"] < 2:
        return inliers
    return sample


def _candidates(sample, views):
    """分别优化四种初值，在相同点集上用双向最近邻平均距离之和选优。

    返回获胜方法名、各方法的初始和最终模型及曲线、毫米评分和失败原因。
    各初值的可见采样位置不同，不能直接比较优化器的像素残差。
    """
    tree = cKDTree(sample)
    candidates, losses, errors = {}, {}, {}
    for name, init in METHODS.items():
        try:
            if len(sample) < 5:
                raise ValueError("fewer than 5 points")
            model, initial = init(sample)
            # 优化器原地更新模型，保留优化前参数供同一份仿真代码评分。
            before = model.copy()
            curve = _refine(model, initial, views, sample)
            loss = float(
                tree.query(curve)[0].mean()
                + cKDTree(curve).query(sample)[0].mean()
            )
            if not np.isfinite(loss):
                raise ValueError("non-finite candidate")
            candidates[name] = (before, initial, model, curve)
            losses[name] = 1000 * loss
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            errors[name] = str(exc)
    best = min(losses, key=losses.get) if losses else None
    return best, candidates, losses, errors


def _geometry(rows, initial=False):
    """合并点云和弧线，逐段偏移顶点索引，避免不同簇之间出现连线。"""
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(
        np.vstack([row[1] for row in rows])
    )
    cloud.paint_uniform_color(BLUE)
    lines = o3d.geometry.LineSet()
    vertices = []
    edges = []
    offset = 0
    for info, _, curve in rows:
        if info.get("split_segments") and not initial:
            for segment in info["split_segments"]:
                vertices.append(np.array([segment["start"], segment["end"]]))
                edges.append(np.array([[offset, offset + 1]]))
                offset += 2
            continue
        if curve is None:
            continue
        if initial and "initial" in info:
            model = info["initial"]
            t = np.linspace(*info["interval_rad"], len(curve))
            unit = np.column_stack((np.cos(t), np.sin(t)))
            curve = (
                model["center_m"] + (unit * model["radii_m"]) @ model["axes"]
            )
        indices = np.arange(len(curve) - 1) + offset
        edges.append(np.column_stack((indices, indices + 1)))
        vertices.append(curve)
        offset += len(curve)
    if vertices:
        lines.points = o3d.utility.Vector3dVector(np.vstack(vertices))
        lines.lines = o3d.utility.Vector2iVector(np.vstack(edges))
        lines.paint_uniform_color([1.0, 0.85, 0.15] if initial else RED)
    return cloud, lines


def _visualize(rows, region, intersections, plane_only, line_json=None):
    """在同一窗口浏览各簇，仅切换图层时保留相机视角。"""
    ids = [row[0]["region3d"] for row in rows]
    index = None if region is None else ids.index(region)
    vis = o3d.visualization.VisualizerWithKeyCallback()
    if not vis.create_window(
        "ASL | N/B: next/prev   A: all   Space: layers   I: initial  P: planes",
        1280,
        800,
    ):
        print("无法打开 Open3D 窗口，拟合参数已保存。")
        return
    options = vis.get_render_option()
    options.background_color = np.array([0.035, 0.045, 0.065])
    options.point_size = 4
    options.line_width = 3
    layer = 0
    initial = False
    planes = plane_only
    fitted_lines = None
    line_json = line_json or pipeline.FIT / "lines.json"
    if line_json.is_file():
        fitted_lines = load_fitted_line_set(line_json)

    def draw(reset):
        """切换簇时重置包围盒，点数不足的簇始终显示原始点。"""
        current = rows if index is None else [rows[index]]
        cloud, lines = _geometry(current, initial)
        vis.clear_geometries()
        if planes or layer != 2 or not lines.has_lines():
            vis.add_geometry(cloud, reset_bounding_box=reset)
        if planes:
            for record, _, _ in current:
                if "plane" in record:
                    for obj in _plane_geometry(
                        record["plane"], intersections[record["region3d"]]
                    ):
                        vis.add_geometry(obj, reset_bounding_box=reset)
        elif layer != 1 and lines.has_lines():
            vis.add_geometry(lines, reset_bounding_box=reset)
        # 默认流程最后打开的是弧拟合窗口，必须同时画出已拟合的三维直线。
        if (
            fitted_lines is not None
            and fitted_lines.has_lines()
            and not planes
            and layer != 1
        ):
            vis.add_geometry(fitted_lines, reset_bounding_box=False)
        if reset:
            vis.reset_view_point(True)
        title = (
            "全部簇"
            if index is None
            else f"#{ids[index]} {current[0][0]['status']}"
        )
        mode = (
            ("叠加", "原始点云", "拟合弧")[layer]
            if lines.has_lines()
            else "仅原始点云"
        )
        info = current[0][0]
        if planes:
            info = info.get("plane", {})
            mode = "初始平面(黄) / 最终平面(绿) / 射线交点(白)"
        if index is not None and info.get("selected"):
            method = info["selected"]
            loss = info["candidate_loss_mm"][method]
            title += f" {method} | 双向距离和 {loss:.2f} mm"
        if index is not None and "initial_px" in info:
            title += f" {info['views']} views"
            title += f" {info['initial_px']:.3f} -> {info['final_px']:.3f} px"
        print(title, mode, "初始" if initial else "最终", flush=True)
        return False

    def move(step):
        """从全局视图进入首簇或末簇，之后按实际簇编号循环。"""
        nonlocal index
        if step == 0:
            index = None
        elif index is None:
            index = 0 if step > 0 else len(rows) - 1
        else:
            index = (index + step) % len(rows)
        return draw(True)

    def toggle(_):
        """轮换叠加、仅点云和仅拟合弧三种模式。"""
        nonlocal layer
        layer = (layer + 1) % 3
        return draw(False)

    def compare(_):
        """保持相机不动，切换黄色初始弧与橙红色最终弧。"""
        nonlocal initial
        initial = not initial
        return draw(False)

    def show_planes(_):
        """切换平面诊断和拟合曲线，不改变相机视角。"""
        nonlocal planes
        planes = not planes
        return draw(False)

    vis.register_key_callback(ord("P"), show_planes)
    vis.register_key_callback(ord("I"), compare)
    vis.register_key_callback(ord("N"), lambda _: move(1))
    vis.register_key_callback(ord("B"), lambda _: move(-1))
    vis.register_key_callback(ord("A"), lambda _: move(0))
    vis.register_key_callback(32, toggle)
    try:
        draw(True)
        vis.run()
    finally:
        vis.destroy_window()


def _cached_arc_rows(xyz, ids, path):
    """从已保存的 ``arcs.json`` 重建可视化所需的点云和弧采样。

    Args:
      xyz: 关联点。
      ids: 与 ``xyz`` 对齐的簇号。
      path: ``arcs.json``。

    Returns:
      与拟合主循环相同结构的 ``(info, points, curve)`` 列表。
    """
    records = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for info in records:
        points = xyz[ids == int(info["region3d"])]
        curve = None
        if info.get("status") == "ok" and "interval_rad" in info:
            t = np.linspace(*info["interval_rad"], 512)
            unit = np.column_stack((np.cos(t), np.sin(t)))
            curve = np.asarray(info["center_m"]) + (
                unit * info["radii_m"]
            ) @ np.asarray(info["axes"])
        rows.append((info, points, curve))
    return rows


def main():
    """@brief 读取关联结果，逐簇记录参数或失败原因，写入独立目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=pipeline.ASSOCIATION / "clusters.npz"
    )
    parser.add_argument("--out", type=Path, default=pipeline.FIT)
    parser.add_argument("--region", type=int, help="初始显示的 region3d 编号")
    parser.add_argument("--no-window", action="store_true", help="只导出参数")
    parser.add_argument(
        "--plane-only", action="store_true", help="只估计平面并查看射线交点"
    )
    add_options(parser)
    add_jobs(parser)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    filename = "planes.json" if args.plane_only else "arcs.json"
    identity = {
        "inputs": input_digest(
            (assoc.DEFAULT_ALIGN, "*/frame.json"),
            (assoc.DEFAULT_ASL, "*/asl_groups.json"),
            (assoc.DEFAULT_REGION_ROOT, "*/region.npy"),
            (pipeline.VOTES / "all/votes", "*.npy"),
        ),
        "stage": "6-plane" if args.plane_only else "6",
        "input": stamp(args.input),
        "lookup": stamp(args.input.parent / "lookup.json"),
    }
    cache_path = args.out / (
        "cache_planes.json" if args.plane_only else "cache.json"
    )
    with np.load(args.input) as data:
        xyz = np.asarray(data["xyz"], dtype=float)
        ids = data["region3d"]
    if not ids.size or (args.region is not None and args.region not in ids):
        parser.error("点云为空或找不到指定的 region3d")
    # 缓存射线交点，保证再次打开窗口时仍可查看平面图层。
    hit_path = (args.out / filename).with_suffix(".hits.npz")

    def finish(rows=None, intersections=None):
        """全景显示筛选结果，保留逐簇诊断所需的原始点和平面。"""
        line_path = args.out / "lines.json"
        allowed = None
        if not args.plane_only and args.filter != "none":
            selected = final_file(args.out / filename, args, False)
            if line_path.is_file():
                line_path = final_file(line_path, args, True)
            allowed = {
                r["region3d"]: r.get("segments")
                for r in json.loads(selected.read_text(encoding="utf-8"))
            }
        if args.no_window:
            return
        if rows is None:
            rows = _cached_arc_rows(xyz, ids, args.out / filename)
            with np.load(hit_path) as data:
                intersections = {int(k): data[k] for k in data.files}
        if allowed is not None:
            rows = [
                (
                    dict(info, split_segments=allowed.get(info["region3d"])),
                    points,
                    curve if info["region3d"] in allowed else None,
                )
                for info, points, curve in rows
            ]
        _visualize(rows, args.region, intersections, args.plane_only, line_path)

    if skip_if_cached(
        args.overwrite,
        cache_path,
        identity,
        [args.out / filename, hit_path],
        "fit arcs" if not args.plane_only else "fit planes",
    ):
        finish()
        return
    print("正在读取多视角观测并估计空间平面…", flush=True)
    # 外层按簇调度，避免距离变换再次启动全核线程池。
    cv2.setNumThreads(1)
    views = _observations(args.input.parent)
    intersections = {}
    rows = []
    region_ids = np.unique(ids)

    def fit_region(rid):
        """每个簇独立拟合，交点和曲线由主线程按簇号收集。"""
        hits = None
        points = xyz[ids == rid]
        info = dict(region3d=int(rid), count=len(points), status="ok")
        try:
            plane, hits, inliers = _plane(points, views[int(rid)])
            info["plane"] = plane
            if args.plane_only:
                return (info, points, None), hits
            sample = _samples(plane, hits, inliers)
            best, candidates, losses, errors = _candidates(
                sample, views[int(rid)]
            )
            info.update(
                selected=best, candidate_loss_mm=losses, candidate_errors=errors
            )
            if best is None:
                raise ValueError("all initializations failed")
            _, _, params, curve = candidates[best]
            info.update(params)
        except (ValueError, np.linalg.LinAlgError) as exc:
            info["status"] = str(exc)
            curve = None
        return (info, points, curve), hits

    results = ordered_map(fit_region, region_ids, args.jobs)
    for row, hits in track(results, "拟合椭圆弧", total=len(region_ids)):
        if hits is not None:
            intersections[row[0]["region3d"]] = hits
        rows.append(row)
    (args.out / filename).write_text(
        json.dumps([r[0] for r in rows], indent=2, allow_nan=False),
        encoding="utf-8",
    )
    np.savez(hit_path, **{str(k): v for k, v in intersections.items()})
    write_cache(cache_path, identity)

    print("Planes", sum("plane" in r[0] for r in rows), "/", len(rows))
    if not args.plane_only:
        print(f"Fitted {sum(r[2] is not None for r in rows)}/{len(rows)}")
    finish(rows, intersections)


if __name__ == "__main__":
    main()
