"""对有限三维线段和椭圆弧按三维长度筛选。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ASL_pipeline import paths
from ASL_pipeline.cache import skip_if_cached, stamp, write_cache

DEFAULT_LENGTH = 0.08


def arc_points(arc: dict) -> np.ndarray:
    """采样可见参数区间，保留跨越整周边界的起止角。

    Args:
        arc: 含中心、半轴、正交基和起止角的成功拟合记录。

    Returns:
        按参数角排序的世界坐标，形状为 (1025, 3)。
    """
    t = np.linspace(*arc["interval_rad"], 1025)
    unit = np.column_stack((np.cos(t), np.sin(t)))
    return arc["center_m"] + (unit * arc["radii_m"]) @ arc["axes"]


def add_options(parser: argparse.ArgumentParser) -> None:
    """向第六步或独立筛选入口注册共用选项。

    Args:
        parser: 原地扩展的命令行解析器。
    """
    parser.add_argument("--no-split", action="store_true", help="仅按长度筛选")
    parser.add_argument(
        "--min-quality",
        type=_quality,
        default=0.70,
        help="低于此 F1 时尝试分割",
    )
    parser.add_argument(
        "--filter", choices=("length", "none"), default="length"
    )
    parser.add_argument(
        "--min-length",
        type=_threshold,
        default=DEFAULT_LENGTH,
        help="最短保留长度，单位米",
    )


def _quality(value):
    """要求优度阈值位于闭区间 [0, 1]。"""
    value = _threshold(value)
    if value > 1:
        raise argparse.ArgumentTypeError("拟合优度不能超过 1")
    return value


def _threshold(value):
    """拒绝负数、无穷值和非数，防止误清空结果。"""
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("阈值必须是非负有限数")
    return value


def _select(raw, lines, threshold):
    """按每条有限线段或可见弧的长度筛选，保留原簇号。"""
    selected = []
    for row in raw:
        if not lines and row["status"] != "ok":
            continue
        kept = []
        for piece in row["segments"] if lines else [row]:
            if lines:
                length = float(
                    np.linalg.norm(np.asarray(piece["end"]) - piece["start"])
                )
            else:
                delta = np.diff(arc_points(piece), axis=0)
                length = float(np.linalg.norm(delta, axis=1).sum())
            # 容忍端点相减造成的浮点误差，保留恰好等于阈值的段。
            if length + 1e-9 >= threshold:
                kept.append(dict(piece, length_m=length))
        if kept:
            selected.append(dict(row, segments=kept) if lines else kept[0])
    return selected


def filter_file(source: Path, args: argparse.Namespace, lines: bool) -> Path:
    """按选定策略缓存筛选后的 JSON，原始拟合结果始终保留。

    Args:
        source: 原始拟合文件。
        args: 含筛选模式、阈值和强制刷新标志的参数。
        lines: 真表示直线，假表示弧线。

    Returns:
        当前模式对应的输出路径。关闭筛选时返回原路径。
    """
    if args.filter == "none":
        return source
    target = source.parent / "filtered" / "length" / source.name
    cache = target.with_suffix(".cache.json")
    identity = {
        "source": stamp(source),
        "threshold": args.min_length,
        "version": 1,
    }
    if skip_if_cached(
        args.overwrite or not cache.exists(),
        cache,
        identity,
        [target],
        "length",
    ):
        return target
    raw = json.loads(source.read_text(encoding="utf-8"))
    selected = _select(raw["lines"] if lines else raw, lines, args.min_length)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lines": selected} if lines else selected
    target.write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    write_cache(cache, identity)
    return target


def final_file(source, args, lines):
    """在长度缓存之后单独缓存优度评价和分割结果。

    Args:
        source: 原始拟合 JSON 路径。
        args: 第六步或独立筛选入口的命令行参数。
        lines: 是否为普通直线分支。

    Returns:
        当前显示模式使用的文件路径。
    """
    from ASL_pipeline.step06_fit.fit_quality import evaluate

    selected = filter_file(source, args, lines)
    if args.filter == "none" or args.no_split:
        return selected
    if lines:
        clusters = (
            getattr(args, "assoc_dir", paths.ASSOCIATION / "lines")
            / "clusters.npz"
        )
    else:
        clusters = getattr(args, "input", paths.ASSOCIATION / "clusters.npz")
    target = selected.parent.parent / "quality" / selected.name
    cache = target.with_suffix(".cache.json")
    identity = dict(
        source=stamp(selected),
        clusters=stamp(clusters),
        version=1,
        threshold=args.min_quality,
        min_length=args.min_length,
    )
    if skip_if_cached(
        args.overwrite or not cache.exists(),
        cache,
        identity,
        [target],
        "quality",
    ):
        return target
    raw = json.loads(selected.read_text(encoding="utf-8"))
    with np.load(clusters) as data:
        xyz, ids = data["xyz"], data["region3d"]
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    results = []
    for row in raw["lines"] if lines else raw:
        i = row["region3d"]
        lo, hi = np.searchsorted(sorted_ids, [i, i + 1])
        curves = (
            [[s["start"], s["end"]] for s in row["segments"]]
            if lines
            else [arc_points(row)]
        )
        results.append(
            evaluate(
                row,
                xyz[order[lo:hi]],
                curves,
                args.min_quality,
                args.min_length,
            )
        )
    splits = [
        r["region3d"] for r in results if r["quality"]["decision"] == "split"
    ]
    print(f"{source.name} 通过分割的簇 {splits}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {"lines": results} if lines else results, indent=2, allow_nan=False
        ),
        encoding="utf-8",
    )
    write_cache(cache, identity)
    return target


def main():
    """按长度筛选已有拟合结果，打印保留数量并可选打开三维窗口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    folder = paths.FIT
    line_path = final_file(folder / "lines.json", args, True)
    arc_path = final_file(folder / "arcs.json", args, False)
    lines = json.loads(line_path.read_text(encoding="utf-8"))["lines"]
    rows = json.loads(arc_path.read_text(encoding="utf-8"))
    lines.extend(r for r in rows if r["status"] == "split")
    arcs = [r for r in rows if r["status"] == "ok"]
    count = sum(len(row["segments"]) for row in lines)
    print(f"保留直线段 {count} 条，椭圆弧 {len(arcs)} 条")
    if not args.no_window:
        import open3d as o3d
        from ASL_pipeline.step06_fit.fit_assoc_lines import fitted_line_set

        geometry = fitted_line_set(lines)
        for arc in arcs:
            points = arc_points(arc)
            ids = np.arange(len(points) - 1)
            curve = o3d.geometry.LineSet(
                o3d.utility.Vector3dVector(points),
                o3d.utility.Vector2iVector(np.column_stack((ids, ids + 1))),
            )
            curve.paint_uniform_color([1, 0.32, 0.08])
            geometry += curve
        if geometry.has_lines():
            o3d.visualization.draw_geometries(
                [geometry], window_name=f"ASL | {args.filter}"
            )
        else:
            print("当前阈值下没有保留的线段或弧。")


if __name__ == "__main__":
    main()
