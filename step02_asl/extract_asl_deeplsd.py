#!/usr/bin/env python3
"""用已有 DeepLSD 场分别提取普通直线和弧支撑线段。

mylsd_from_fields → groupLSs(scale=1) → 默认覆盖角 >= 1°。
结果写入 output/02_asl/。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from ASL_pipeline import paths
from ASL_pipeline.cache import cache_hit, stamp, write_cache
from ASL_pipeline.progress import track

from . import semantic_groups, straight_lines
from .generateEllipseCandidates import (
    NOTDEF,
    calcuGroupCoverage,
    groupLSs,
    ll_angle_from_fields,
    mylsd_from_fields,
)

MIN_COVERAGE_DEG = 1.0
MIN_COVERAGE_RAD = math.radians(MIN_COVERAGE_DEG)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ASL_FIELDS = ("x1", "y1", "x2", "y2", "dx", "dy", "length", "polarity")
DEFAULT_IMAGE_DIR = paths.IMAGES
DEFAULT_FIELD_DIR = paths.FIELDS
DEFAULT_DETECT_DIR = paths.ASL
DEFAULT_SEMANTIC_DIR = paths.OUTPUT / "semantic"
SEMANTIC_COLORS_RGB = (
    (255, 80, 60),
    (60, 180, 255),
    (80, 220, 100),
    (240, 180, 40),
    (180, 80, 220),
    (40, 220, 200),
)
MANIFEST_FIELDS = (
    "input_path",
    "width",
    "height",
    "asl_count",
    "non_asl_count",
    "group_count_raw",
    "semantic_status",
    "semantic_cuts",
    "group_count",
    "min_coverage_radians",
    "elapsed_seconds",
    "error",
    "skipped",
)


def _write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def list_images(image_dir, recursive):
    iterator = image_dir.rglob("*") if recursive else image_dir.glob("*")
    paths = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    ]
    return sorted(
        paths, key=lambda path: path.relative_to(image_dir).as_posix()
    )


def filter_groups_by_coverage(
    lines, groups, coverages, min_coverage=MIN_COVERAGE_RAD
):
    kept = []
    kept_cov = []
    for indices, cov in zip(groups, coverages, strict=False):
        if float(cov) >= min_coverage and indices:
            kept.append([int(i) for i in indices])
            kept_cov.append(float(cov))
    return kept, kept_cov


def group_color(group_id, group_count):
    hue = int(180.0 * (group_id + 0.5) / max(group_count, 1)) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def overlay_semantic_masks(image, masks, src_weight=0.65, mask_weight=0.35):
    canvas = image.astype(np.float32)
    masks = np.asarray(masks)
    if masks.ndim < 3 or masks.shape[0] == 0:
        return image.copy()
    for index, mask in enumerate(masks):
        occupied = np.asarray(mask).astype(bool)
        if not occupied.any():
            continue
        rgb = SEMANTIC_COLORS_RGB[index % len(SEMANTIC_COLORS_RGB)]
        color_bgr = np.array((rgb[2], rgb[1], rgb[0]), dtype=np.float32)
        canvas[occupied] = (
            src_weight * canvas[occupied] + mask_weight * color_bgr
        )
    return np.clip(canvas, 0, 255).astype(np.uint8)


def draw_groups(image, lines, groups, masks=None):
    """按组上色画 ASL，组号标在组中心；未入组的线段用灰色。"""
    canvas = (
        overlay_semantic_masks(image, masks)
        if masks is not None
        else image.copy()
    )
    thickness = max(2, int(round(min(image.shape[:2]) / 400.0)))
    font_scale = max(0.4, thickness * 0.35)
    unused = set(range(len(lines)))
    for gid, indices in enumerate(groups):
        if not indices:
            continue
        unused.difference_update(indices)
        color = group_color(gid, max(len(groups), 1))
        xs, ys = [], []
        for asl_index in indices:
            row = lines[asl_index]
            p1 = (int(round(row[0])), int(round(row[1])))
            p2 = (int(round(row[2])), int(round(row[3])))
            cv2.line(canvas, p1, p2, (20, 20, 20), thickness + 2, cv2.LINE_AA)
            cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)
            xs.extend([row[0], row[2]])
            ys.extend([row[1], row[3]])
        cx = int(round(float(np.mean(xs))))
        cy = int(round(float(np.mean(ys))))
        cv2.putText(
            canvas,
            str(gid),
            (cx + 4, cy - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    for asl_index in unused:
        row = lines[asl_index]
        p1 = (int(round(row[0])), int(round(row[1])))
        p2 = (int(round(row[2])), int(round(row[3])))
        cv2.line(canvas, p1, p2, (80, 80, 80), 1, cv2.LINE_AA)
    return canvas


def colorize_modgrad(modgrad):
    """画出送进 LSD 的伪梯度幅值 max(5-df, 0)。"""
    peak = max(float(np.percentile(modgrad, 99)), 1e-6)
    heat = (255 * np.clip(modgrad / peak, 0, 1)).astype(np.uint8)
    return cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)


def colorize_used_angles(angles):
    """画出送进 LSD 的 level-line 角；NOTDEF 像素保持黑色。"""
    vis = np.zeros((*angles.shape, 3), dtype=np.uint8)
    valid = angles != NOTDEF
    if not np.any(valid):
        return vis
    hue = (np.mod(angles[valid], 2 * math.pi) / (2 * math.pi) * 179).astype(
        np.uint8
    )
    hsv = np.stack(
        [hue, np.full_like(hue, 220), np.full_like(hue, 255)], axis=-1
    )
    vis[valid] = cv2.cvtColor(hsv.reshape(-1, 1, 3), cv2.COLOR_HSV2BGR).reshape(
        -1, 3
    )
    return vis


def write_vis_groups(
    image, lines, groups, target, stem, semantic_dir, angles=None, modgrad=None
):
    npy_path = semantic_dir / "npy" / f"{stem}.npy"
    masks = np.load(npy_path) if npy_path.is_file() else None
    cv2.imwrite(
        str(target / "vis_groups.jpg"), draw_groups(image, lines, groups, masks)
    )
    if modgrad is not None:
        cv2.imwrite(str(target / "vis_modgrad.jpg"), colorize_modgrad(modgrad))
    if angles is not None:
        cv2.imwrite(
            str(target / "vis_angles.jpg"), colorize_used_angles(angles)
        )


def _save_non_asl(target, image, segments, lines, groups, minimum):
    """保留所有通过验证的直线，长度门槛只控制叠图，标签与 CSV 从 1 对齐。"""
    fields = (
        "id",
        "x1",
        "y1",
        "x2",
        "y2",
        "dx",
        "dy",
        "length_px",
        "width_px",
        "log_nfa",
        "pixels",
    )
    labels = np.zeros(image.shape[:2], dtype=np.int32)
    canvas = image.copy()
    rows = []
    for index, (rec, score, pixels) in enumerate(segments, 1):
        for x, y in pixels:
            labels[y, x] = index
        length = math.hypot(rec.x2 - rec.x1, rec.y2 - rec.y1)
        rows.append(
            dict(
                id=index,
                x1=rec.x1,
                y1=rec.y1,
                x2=rec.x2,
                y2=rec.y2,
                dx=rec.dx,
                dy=rec.dy,
                length_px=length,
                width_px=rec.width,
                log_nfa=score,
                pixels=len(pixels),
            )
        )
        if length >= minimum:
            xy = np.rint([[rec.x1, rec.y1], [rec.x2, rec.y2]]).astype(int)
            cv2.line(canvas, *xy, (255, 215, 36), 2, cv2.LINE_AA)
    _write_csv(target / "non_asl_segments.csv", fields, rows)
    np.save(target / "non_asl_region.npy", labels)
    for name in ("vis_non_asl", "vis_asl_native"):
        if name == "vis_asl_native":
            for i in sorted({i for group in groups for i in group}):
                xy = np.rint(lines[i, :4].reshape(2, 2)).astype(int)
                cv2.line(canvas, *xy, (32, 115, 255), 2, cv2.LINE_AA)
        if not cv2.imwrite(str(target / f"{name}.jpg"), canvas):
            raise OSError(f"无法写入 {name}.jpg")


def process_image(
    image_path,
    relative,
    field_dir,
    detect_root,
    semantic_dir,
    min_coverage=MIN_COVERAGE_RAD,
    minimum=20.0,
    mpg=None,
    native_only=False,
    semantic_mode="compatible",
):
    started = time.time()
    stem = Path(relative).with_suffix("")
    target = detect_root / stem
    target.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法读取图像")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    df = np.load(field_dir / stem / "df.npy")
    line_level = np.load(field_dir / stem / "line_level.npy")
    non_asl = []
    lines, region, angles, modgrad = mylsd_from_fields(
        gray, df, line_level, non_asl=non_asl
    )
    lines = np.asarray(lines, dtype=np.float64).reshape((-1, 8))
    np.save(target / "region.npy", region)
    np.save(target / "used_angles.npy", angles.astype(np.float32))
    np.save(target / "used_modgrad.npy", modgrad.astype(np.float32))
    groups = groupLSs(lines, region, scale=1.0)
    raw_count = len(groups)
    groups, report = semantic_groups.split_groups(
        lines,
        groups,
        semantic_dir / "npy" / f"{stem}.npy",
        gray.shape,
        semantic_mode,
    )
    (target / "semantic_groups.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 拆分改变首尾切线，必须重新计算每段的覆盖角。
    coverages = calcuGroupCoverage(lines, groups)
    kept, kept_cov = filter_groups_by_coverage(
        lines, groups, coverages, min_coverage
    )
    asl_rows = [
        dict(
            zip(
                ASL_FIELDS,
                [float(x) for x in row[:7]] + [int(row[7])],
                strict=False,
            )
        )
        for row in lines
    ]
    _write_csv(target / "asl_segments.csv", ASL_FIELDS, asl_rows)
    group_rows = []
    for gid, (indices, cov) in enumerate(zip(kept, kept_cov, strict=False)):
        pols = sorted({int(lines[i, 7]) for i in indices})
        group_rows.append(
            {
                "group_id": gid,
                "asl_indices": indices,
                "polarity": pols,
                "line_count": len(indices),
                "coverage_radians": cov,
            }
        )
    (target / "asl_groups.json").write_text(
        json.dumps(group_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_vis_groups(
        image, lines, kept, target, stem, semantic_dir, angles, modgrad
    )
    _save_non_asl(target, image, non_asl, lines, kept, minimum)
    if not native_only:
        _straight(image, df, line_level, lines, kept, target, minimum, mpg)
    metadata = {
        "input_path": str(relative),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "asl_count": int(lines.shape[0]),
        "non_asl_count": len(non_asl),
        "group_count_raw": raw_count,
        "semantic_status": report["status"],
        "semantic_cuts": len(groups) - raw_count,
        "group_count": len(kept),
        "min_coverage_radians": float(min_coverage),
        "min_coverage_degrees": math.degrees(min_coverage),
        "elapsed_seconds": time.time() - started,
        "error": "",
        "skipped": False,
    }
    (target / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def _straight(image, df, level, lines, groups, target, minimum, mpg):
    """仅使用通过覆盖角筛选的弧组去重，保留其他区域的普通直线。"""
    ids = sorted({i for group in groups for i in group})
    segments = lines[ids, :4].reshape(-1, 2, 2)
    return straight_lines.detect(
        image, df, level, segments, target, minimum, mpg
    )


def main():
    """提取弧支撑线段，保存分组、像素归属和可视化。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--field-dir", type=Path, default=DEFAULT_FIELD_DIR)
    parser.add_argument("--detect-dir", type=Path, default=DEFAULT_DETECT_DIR)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--stems", nargs="*", default=())
    parser.add_argument(
        "--min-coverage-deg", type=float, default=MIN_COVERAGE_DEG
    )
    parser.add_argument(
        "--semantic-dir", type=Path, help="包含 npy 子目录的 SAM2 结果目录"
    )
    parser.add_argument(
        "--semantic-mode",
        choices=("compatible", "strict", "off"),
        default="compatible",
        help="按实例兼容性分组、严格一致或关闭语义检验",
    )
    parser.add_argument(
        "--vis-only",
        action="store_true",
        help="只根据已有 csv/json 重画 vis_groups/modgrad/angles，不重新检测",
    )
    parser.add_argument(
        "--lines-only",
        action="store_true",
        help="读取已有 ASL，单独更新普通直线",
    )
    parser.add_argument(
        "--min-line-length",
        type=float,
        default=20.0,
        help="普通线段最小长度（像素）",
    )
    parser.add_argument(
        "--mpg-source",
        type=Path,
        help="仅科研使用，指定作者的 mpglsd.c 追加直线",
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="只跑 ASL 同源分支，不调用独立直线检测器",
    )
    args = parser.parse_args()
    if args.semantic_dir is None:
        args.semantic_dir = DEFAULT_SEMANTIC_DIR
        # 旧掩码仅属于默认场景。其他场景即使帧名相同也不能借用它。
        root = paths.ROOT.parent
        original = root / "data/ai_001_001/images/scene_cam_00_final_preview"
        legacy = root / "ASL_extraction/sam2.1_hiera_large"
        if (
            not (args.semantic_dir / "npy").is_dir()
            and args.image_dir.resolve() == original.resolve()
            and (legacy / "npy").is_dir()
        ):
            args.semantic_dir = legacy
    if args.native_only and (
        args.lines_only or args.vis_only or args.mpg_source
    ):
        parser.error("--native-only 不能与独立检测或重绘参数同时使用")
    if not np.isfinite(args.min_line_length) or args.min_line_length <= 0:
        parser.error("普通线段最小长度应为正数")
    if args.vis_only and args.lines_only:
        parser.error("--vis-only 与 --lines-only 不能同时使用")
    with tempfile.TemporaryDirectory() as directory:
        _run(args, straight_lines.build_mpg(args.mpg_source, directory))


def _run(args, mpg):
    """同一批次共用一个编译产物，避免逐帧重编译。"""
    if not args.image_dir.is_dir():
        raise SystemExit(f"图像目录不存在: {args.image_dir}")
    paths = list_images(args.image_dir, args.recursive)
    if args.stems:
        wanted = set(args.stems)
        paths = [p for p in paths if p.stem in wanted]
    if args.max_images > 0:
        paths = paths[: args.max_images]
    args.detect_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for path in track(paths, "提取 ASL", total=len(paths)):
        relative = path.relative_to(args.image_dir)
        metadata_path = (
            args.detect_dir / relative.with_suffix("") / "metadata.json"
        )
        if args.vis_only or args.lines_only:
            stem = relative.with_suffix("")
            target = args.detect_dir / stem
            csv_path = target / "asl_segments.csv"
            groups_path = target / "asl_groups.json"
            # 单独更新直线或叠图时，不能复用另一种参数生成的同名文件。
            df_path = args.field_dir / stem / "df.npy"
            ll_path = args.field_dir / stem / "line_level.npy"
            mask = args.semantic_dir / "npy" / f"{stem}.npy"
            inputs = [path, csv_path, groups_path, df_path, ll_path]
            if not args.lines_only:
                inputs.append(mask)
            if args.mpg_source:
                inputs.append(args.mpg_source)
            identity = {
                "inputs": [stamp(f) for f in inputs if f.is_file()],
                "length": args.min_line_length if args.lines_only else None,
            }
            if args.lines_only:
                cache = target / "cache_lines.json"
                names = [
                    "straight_segments.csv",
                    "straight.json",
                    "vis_straight.jpg",
                    "vis_combined.jpg",
                ]
            else:
                cache = target / "cache_vis.json"
                names = ["vis_groups.jpg"]
                if df_path.is_file() and ll_path.is_file():
                    names.extend(
                        [
                            "used_angles.npy",
                            "used_modgrad.npy",
                            "vis_angles.jpg",
                            "vis_modgrad.jpg",
                        ]
                    )
            if (
                not args.overwrite
                and cache.is_file()
                and cache_hit(
                    cache, identity, [target / name for name in names]
                )
            ):
                print(f"cache hit {relative}", flush=True)
                continue
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if (
                image is None
                or not csv_path.is_file()
                or not groups_path.is_file()
            ):
                if args.lines_only:
                    raise FileNotFoundError(
                        f"{relative} 缺少原图或已有 ASL，请先运行第 2 步"
                    )
                print(f"skip vis {relative}", flush=True)
                continue
            with csv_path.open(encoding="utf-8", newline="") as stream:
                lines = np.asarray(
                    [
                        [float(item[name]) for name in ASL_FIELDS]
                        for item in csv.DictReader(stream)
                    ],
                    dtype=np.float64,
                )
            if lines.size == 0:
                lines = np.zeros((0, 8), dtype=np.float64)
            groups = [
                item["asl_indices"]
                for item in json.loads(groups_path.read_text(encoding="utf-8"))
            ]
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
            if args.lines_only:
                stats = _straight(
                    image,
                    np.load(df_path),
                    np.load(ll_path),
                    lines,
                    groups,
                    target,
                    args.min_line_length,
                    mpg,
                )
                # 单独检测会覆盖完整流程的直线产物，标记其旧配置失效。
                write_cache(target / "cache.json", {"updated": "lines"})
                write_cache(cache, identity)
                print(
                    f"{stem} lines={stats['straight_count']}",
                    flush=True,
                )
                continue
            angles = modgrad = None
            if df_path.is_file() and ll_path.is_file():
                angles, modgrad, _ = ll_angle_from_fields(
                    gray, np.load(df_path), np.load(ll_path)
                )
                np.save(target / "used_angles.npy", angles.astype(np.float32))
                np.save(target / "used_modgrad.npy", modgrad.astype(np.float32))
            write_vis_groups(
                image,
                lines,
                groups,
                target,
                stem,
                args.semantic_dir,
                angles,
                modgrad,
            )
            write_cache(cache, identity)
            print(f"vis {relative} -> {target}", flush=True)
            continue
        required = [
            "asl_segments.csv",
            "asl_groups.json",
            "semantic_groups.json",
            "region.npy",
            "non_asl_segments.csv",
            "non_asl_region.npy",
            "vis_asl_native.jpg",
            "vis_non_asl.jpg",
            "vis_groups.jpg",
            "used_angles.npy",
            "used_modgrad.npy",
            "vis_angles.jpg",
            "vis_modgrad.jpg",
        ]
        if not args.native_only:
            required.extend(
                [
                    "straight_segments.csv",
                    "straight.json",
                    "vis_straight.jpg",
                    "vis_combined.jpg",
                ]
            )
        fields = args.field_dir / relative.with_suffix("")
        cache = metadata_path.with_name("cache.json")
        identity = {
            "image": stamp(path),
            "df": stamp(fields / "df.npy"),
            "angle": stamp(fields / "line_level.npy"),
            "coverage": args.min_coverage_deg,
            "semantic_mode": args.semantic_mode,
            "semantic_version": 1,
            "length": args.min_line_length,
            "native_only": args.native_only,
            "mpg": stamp(args.mpg_source) if args.mpg_source else None,
        }
        mask = args.semantic_dir / "npy" / f"{relative.with_suffix('')}.npy"
        if mask.is_file():
            identity["mask"] = stamp(mask)
        products = [
            metadata_path,
            *(metadata_path.parent / n for n in required),
        ]
        if (
            not args.overwrite
            and cache.is_file()
            and cache_hit(cache, identity, products)
        ):
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["skipped"] = True
        else:
            try:
                metadata = process_image(
                    path,
                    relative,
                    args.field_dir,
                    args.detect_dir,
                    args.semantic_dir,
                    math.radians(args.min_coverage_deg),
                    args.min_line_length,
                    mpg,
                    args.native_only,
                    args.semantic_mode,
                )
                write_cache(cache, identity)
                print(
                    f"  ASL={metadata['asl_count']} "
                    f"普通线={metadata['non_asl_count']} "
                    f"{metadata['group_count_raw']} -> "
                    f"{metadata['group_count']} "
                    f"{metadata['elapsed_seconds']:.1f}s"
                )
            except Exception as exc:
                metadata = {
                    "input_path": str(relative),
                    "width": 0,
                    "height": 0,
                    "asl_count": 0,
                    "group_count_raw": 0,
                    "group_count": 0,
                    "elapsed_seconds": 0.0,
                    "error": repr(exc),
                    "skipped": False,
                }
                print(f"  ERROR: {exc}")
        manifest.append(metadata)
    if not args.vis_only and not args.lines_only:
        manifest_path = args.detect_dir / "manifest.csv"
        hits = sum(bool(row.get("skipped")) for row in manifest)
        print(f"cache hit detect_dir: {hits}/{len(manifest)}", flush=True)
        # 全部命中且帧列表一致时保留原始耗时，避免刷新清单时间戳。
        unchanged = False
        if hits == len(manifest) and manifest_path.is_file():
            with manifest_path.open(encoding="utf-8", newline="") as stream:
                previous = list(csv.DictReader(stream))
            unchanged = [row.get("input_path") for row in previous] == [
                row["input_path"] for row in manifest
            ] and not any(row.get("error") for row in previous)
        if not unchanged:
            _write_csv(manifest_path, MANIFEST_FIELDS, manifest)
    if manifest:
        checked = sum(r.get("semantic_status") == "checked" for r in manifest)
        missing = sum(r.get("semantic_status") == "missing" for r in manifest)
        cuts = sum(r.get("semantic_cuts", 0) for r in manifest)
        print(f"语义检验 {checked} 帧，缺掩码 {missing} 帧，切断 {cuts} 处")
    print(f"完成: {len(paths)} 张，detect={args.detect_dir}")
    if not paths or any(row.get("error") for row in manifest):
        raise SystemExit("图像为空或存在提取错误，请检查 manifest.csv")


if __name__ == "__main__":
    main()
