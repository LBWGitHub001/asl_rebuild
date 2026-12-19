"""对比多视角椭圆弧的四种初始化与多初值选择，分别评价曲线和母椭圆。"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from matplotlib.figure import Figure
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from ASL_pipeline import paths as pipeline
from ASL_pipeline.cache import input_digest, skip_if_cached, write_cache
from ASL_pipeline.progress import track
from ASL_pipeline.step06_fit import fit_assoc_ellipses as fit

IDS = (57, 64, 98)
OUT = pipeline.SIMULATION


def _truth(ratio, span, phase):
    """固定长半轴为 180 mm，改变参数角范围和中点位置，保留精确中心。"""
    radii = np.array([0.18, 0.18 / ratio])
    t = np.deg2rad(phase + np.linspace(-span / 2, span / 2, 512))
    xy = np.column_stack((np.sin(t), -np.cos(t))) * radii
    return np.column_stack((xy, np.zeros(len(t)))), radii


def _cameras():
    """构造八台朝向原点的标定相机，覆盖不同方位和俯角。"""
    intrinsic = np.array([[887, 0, 512], [0, 887, 384], [0, 0, 1]])
    for theta in np.arange(8) * np.pi / 4:
        center = np.array(
            [
                0.48 * np.cos(theta),
                0.48 * np.sin(theta),
                1 + 0.18 * np.cos(2 * theta),
            ]
        )
        z = -center / np.linalg.norm(center)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        rotation = np.stack((x, np.cross(z, x), z))
        yield intrinsic @ rotation @ np.column_stack((np.eye(3), -center))


def _simulate(truth, cameras, width, noise_mm, seed):
    """独立模拟体素质心误差、像素量化、视角偏差与部分遮挡。"""
    rng = np.random.default_rng(seed)
    count = 160
    points = truth[np.linspace(0, 511, count).astype(int)]
    points += rng.normal(size=points.shape) * noise_mm / 1000
    views = []
    for i, camera in enumerate(cameras):
        q = truth @ camera[:, :3].T + camera[:, 3]
        uv = q[:, :2] / q[:, 2:]
        # 在图像法向扩展像素带。第一帧保留全弧，其余帧随机裁掉端部。
        tangent = np.gradient(uv, axis=0)
        normal = (
            tangent[:, ::-1]
            * [-1, 1]
            / np.linalg.norm(tangent, axis=1)[:, None]
        )
        offset = rng.normal() * 0.2 * width
        left, right = rng.integers(0, 100, size=2) if i else (0, 0)
        band = (
            uv[:, None, :]
            + normal[:, None, :]
            * (np.arange(-width, width + 1) + offset)[None, :, None]
        )
        pixels = np.rint(band[left : 512 - right]).reshape(-1, 2).astype(int)
        pixels = pixels[((pixels >= 0) & (pixels < [1024, 768])).all(1)]
        if len(pixels) >= 5 and q[:, 2].min() > 0:
            views.append((camera, np.unique(pixels, axis=0)))
    return points, views


RATIOS = (1.0, 1.5, 2.0, 3.0, 5.0)
SPANS = (30, 60, 90, 120, 180, 270)
NAMES = (*fit.METHODS, "multi")
COLORS = ("#e45726", "#148766", "#9656bc", "#cb8a0e", "#1768bf")


def _reverse(curve, direction):
    """统计沿真值弦方向的反向行程，与曲线的遍历顺序无关。"""
    travel = np.diff(curve, axis=0) @ direction
    return (abs(travel).sum() - abs(travel.sum())) / 2


def _metrics(truth, radii, curve, model):
    """在世界坐标评估弧段与母椭圆；扣除长弧本身的自然回转。"""
    direction = truth[-1] - truth[0]
    direction /= np.linalg.norm(direction)
    reverse = max(0.0, _reverse(curve, direction) - _reverse(truth, direction))
    distance = max(
        cKDTree(a).query(b)[0].max()
        for a, b in [(truth, curve), (curve, truth)]
    )
    a, b = np.sort(model["radii_m"])[::-1]
    return dict(
        hausdorff_mm=float(1000 * distance),
        reverse_mm=float(1000 * reverse),
        folded=bool(reverse > 0.001),
        ratio=float(a / b),
        major_error_pct=float(100 * abs(a / radii[0] - 1)),
        minor_error_pct=float(100 * abs(b / radii[1] - 1)),
        center_mm=float(1000 * np.linalg.norm(model["center_m"])),
    )


def _compare(points, views, truth=None, radii=None):
    """复用 fit 的平面与优化器，按观测选解，真值仅用于事后评分。"""
    plane, hits, inliers = fit._plane(points, views)
    sample = fit._samples(plane, hits, inliers)
    best, candidates, losses, errors = fit._candidates(sample, views)
    scores = {name: {"error": error} for name, error in errors.items()}
    curves = {}
    for name, (before, initial, model, curve) in candidates.items():
        curves[name] = curve
        scores[name] = dict(initial={}, loss_mm=losses[name])
        if truth is not None:
            scores[name]["initial"] = _metrics(truth, radii, initial, before)
            scores[name]["final"] = _metrics(truth, radii, curve, model)
    if best is not None:
        scores["multi"] = dict(scores[best], selected=best)
        curves["multi"] = curves[best]
    else:
        scores["multi"] = {"error": "all initializations failed"}
    return scores, sample, curves


def _case(case):
    """同一几何和种子下各方法共享观测。仅传回绘图所需的少数样本。"""
    ratio, span, phase, width, noise, seed = case
    truth, radii = _truth(ratio, span, phase)
    points, views = _simulate(truth, _cameras(), width, noise, seed)
    row = dict(
        ratio=ratio,
        span_deg=span,
        phase_deg=phase,
        band_px=2 * width + 1,
        noise_mm=noise,
        seed=seed,
    )
    try:
        scores, sample, curves = _compare(points, views, truth, radii)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return dict(row, **{name: {"error": str(exc)} for name in NAMES}), None
    show = (
        ratio in (1.5, 3.0, 5.0)
        and span in (30, 90, 270)
        and phase == 45
        and width == 2
        and noise == 2
        and seed == 0
    )
    return dict(row, **scores), (truth, sample, curves) if show else None


def _summary(rows):
    """报告有效样本数和中位误差，失败不当作零误差。"""
    result = {}
    for name in NAMES:
        valid = [r[name]["final"] for r in rows if "final" in r[name]]
        stats = dict(total=len(rows), valid=len(valid))
        if valid:
            for key in (
                "hausdorff_mm",
                "major_error_pct",
                "minor_error_pct",
                "center_mm",
            ):
                stats[key] = float(np.median([v[key] for v in valid]))
            stats["fold_rate"] = float(np.mean([v["folded"] for v in valid]))
        result[name] = stats
    return result


def _grid(repeats, jobs):
    """覆盖全部组合，每个重复使用不同随机种子。"""
    cases = list(
        product(RATIOS, SPANS, (0, 45), (0, 2, 5), (0.5, 2.0), range(repeats))
    )
    rows = []
    examples = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        mapped = pool.map(_case, cases)
        for row, example in track(mapped, "短弧仿真", total=len(cases)):
            rows.append(row)
            if example is not None:
                examples[row["ratio"], row["span_deg"]] = example
    summary = dict(
        overall=_summary(rows),
        by_span={
            span: _summary([r for r in rows if r["span_deg"] == span])
            for span in SPANS
        },
    )
    for name, data in [("scores", rows), ("summary", summary)]:
        (OUT / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False), encoding="utf-8"
        )
    return examples


def _plot(ax, origin, axes, sample, curves, reference, synthetic):
    """等比例展示同一组观测，蓝线为多初值选出的结果。"""

    def draw(data, style, color, label, width):
        xy = (data - origin) @ axes.T * 1000
        ax.plot(*xy.T, style, color=color, label=label, ms=2.4, lw=width)

    draw(sample, ".", "#c3d2de", "Ray hits", 1)
    for name, color in zip(NAMES, COLORS, strict=True):
        if name in curves:
            draw(
                curves[name],
                ":" if name == "multi" else "-",
                color,
                name,
                2.8 if name == "multi" else 1.4,
            )
    if synthetic:
        draw(reference, "--", "#162838", "Truth", 1.2)
    else:
        draw(reference, ".", "#263850", "3D cloud", 1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.15)
    ax.tick_params(labelsize=8)


def _save(fig, ax, title, path):
    """把图例放在图外，所有局部坐标统一使用毫米。"""
    fig.legend(
        *ax.get_legend_handles_labels(), loc="outside lower center", ncol=7
    )
    fig.suptitle(title)
    fig.savefig(OUT / path, dpi=155)


def _examples(examples):
    """固定种子、相位及噪声，展示不同轴比与跨度的横向对照。"""
    fig = Figure(figsize=(13, 9), layout="constrained")
    axs = fig.subplots(3, 3)
    for i, ratio in enumerate((1.5, 3.0, 5.0)):
        for j, span in enumerate((30, 90, 270)):
            ax = axs[i, j]
            ax.set_title(f"a/b = {ratio:g}   /   {span}°", fontsize=11)
            if (ratio, span) not in examples:
                ax.text(0.5, 0.5, "Fit failed", ha="center")
                continue
            truth, sample, curves = examples[ratio, span]
            _plot(ax, np.zeros(3), np.eye(3)[:2], sample, curves, truth, True)
    _save(
        fig,
        axs[0, 0],
        "Synthetic arcs (mm)   /   phase 45°   /   5 px band   /   2 mm noise",
        "comparison.png",
    )


def _real_examples():
    """实测簇没有真值，保留原始相机和 3D 点，仅做可视化对照。"""
    folder = pipeline.ASSOCIATION
    views = fit._observations(folder)
    fig = Figure(figsize=(14, 4), layout="constrained")
    axs = fig.subplots(1, 3)
    with np.load(folder / "clusters.npz") as data:
        for ax, rid in zip(axs, IDS, strict=True):
            p = data["xyz"][data["region3d"] == rid]
            origin = p.mean(0)
            axes = np.linalg.svd(p - origin, full_matrices=False)[2][:2]
            scores, sample, curves = _compare(p, views[rid])
            _plot(ax, origin, axes, sample, curves, p, False)
            ax.set_title(f"#{rid} · {scores['multi'].get('selected', 'none')}")
    _save(fig, axs[0], "Real clusters   /   local plane (mm)", "real.png")


def main():
    """@brief 运行全部仿真并写出逐例结果、统计摘要和对照图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats", type=int, default=1, help="每种条件的种子数量"
    )
    parser.add_argument("--jobs", type=int, default=6, help="工作进程数")
    parser.add_argument(
        "--synthetic-only", action="store_true", help="跳过真实数据"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.repeats, args.jobs) < 1:
        parser.error("重复次数和进程数必须为正")
    OUT.mkdir(parents=True, exist_ok=True)
    # 真实观测和合成样本独立失效，切换模式无需再跑 360 组仿真。
    identity = {"stage": "7", "repeats": args.repeats}
    required = [
        OUT / name for name in ("scores.json", "summary.json", "comparison.png")
    ]
    with threadpool_limits(limits=1):
        if not skip_if_cached(
            args.overwrite, OUT / "cache.json", identity, required, "simulation"
        ):
            _examples(_grid(args.repeats, args.jobs))
            write_cache(OUT / "cache.json", identity)
        if not args.synthetic_only:
            real = {
                "ids": IDS,
                "inputs": input_digest(
                    (pipeline.ASSOCIATION, "clusters.npz"),
                    (pipeline.ASSOCIATION, "lookup.json"),
                    (pipeline.ASL, "*/asl_groups.json"),
                    (pipeline.ASL, "*/region.npy"),
                    (pipeline.VOTES / "all/votes", "*.npy"),
                    (pipeline.GEOMETRY, "*/frame.json"),
                ),
            }
            cache = OUT / "cache_real.json"
            if not skip_if_cached(
                args.overwrite or not cache.is_file(),
                cache,
                real,
                [OUT / "real.png"],
                "real examples",
            ):
                _real_examples()
                write_cache(cache, real)
    print(OUT)


if __name__ == "__main__":
    main()
