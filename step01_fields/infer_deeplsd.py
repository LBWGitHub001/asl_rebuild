#!/usr/bin/env python3
"""用 DeepLSD 导出每张图的直线场（距离场 df、方向场 line_level）。

不抽出线段。结果写入 output/01_fields/。
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from deeplsd.models.deeplsd_inference import DeepLSD

from ASL_pipeline import paths
from ASL_pipeline.cache import cache_hit, stamp, write_cache
from ASL_pipeline.progress import track

DEFAULT_IMAGE_DIR = paths.IMAGES
DEFAULT_WEIGHT = (
    Path.home() / ".cache" / "limap" / "line2d" / "DeepLSD" / "deeplsd_md.tar"
)
DEFAULT_OUTPUT_DIR = paths.FIELDS
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MANIFEST_FIELDS = (
    "input_path",
    "width",
    "height",
    "elapsed_seconds",
    "error",
    "skipped",
)
CONF = {
    "detect_lines": False,
}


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


def load_model(weight_path, device):
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    net = DeepLSD(CONF).eval()
    net.load_state_dict(ckpt["model"])
    return net.to(device)


def infer_fields(net, gray, device):
    tensor = (
        torch.tensor(gray[None, None], dtype=torch.float, device=device) / 255
    )
    with torch.no_grad():
        outputs = net({"image": tensor})
    df = outputs["df"][0].detach().float().cpu().numpy()
    line_level = outputs["line_level"][0].detach().float().cpu().numpy()
    return df.astype(np.float32), line_level.astype(np.float32)


def colorize_df(df):
    peak = max(float(np.percentile(df, 99)), 1e-6)
    norm = np.clip(df / peak, 0, 1)
    # Near-line pixels are small df, so invert for a line-like heatmap.
    heat = (255 * (1.0 - norm)).astype(np.uint8)
    return cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)


def colorize_angle(line_level, df):
    hue = np.mod(line_level / np.pi, 1.0)
    hue = (hue * 179).astype(np.uint8)
    sat = np.full_like(hue, 220)
    peak = max(float(np.percentile(df, 99)), 1e-6)
    value = (255 * np.clip(1.0 - df / peak, 0, 1)).astype(np.uint8)
    hsv = np.stack([hue, sat, value], axis=-1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def process_image(net, image_path, relative, output_root, device):
    started = time.time()
    stem_dir = output_root / Path(relative).with_suffix("")
    stem_dir.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("无法读取图像")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    df, line_level = infer_fields(net, gray, device)
    np.save(stem_dir / "df.npy", df)
    np.save(stem_dir / "line_level.npy", line_level)
    vis_df = colorize_df(df)
    vis_angle = colorize_angle(line_level, df)
    panel = np.hstack([bgr, vis_df, vis_angle])
    cv2.imwrite(str(stem_dir / "vis_df.jpg"), vis_df)
    cv2.imwrite(str(stem_dir / "vis_angle.jpg"), vis_angle)
    cv2.imwrite(str(stem_dir / "vis_field.jpg"), panel)
    return {
        "input_path": str(relative),
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "elapsed_seconds": time.time() - started,
        "error": "",
        "skipped": False,
    }


def main():
    """提取线场并汇总所有输入的处理状态。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--weight", type=Path, default=DEFAULT_WEIGHT)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()

    if not args.image_dir.is_dir():
        raise SystemExit(f"图像目录不存在: {args.image_dir}")
    if not args.weight.is_file():
        raise SystemExit(f"权重不存在: {args.weight}")
    paths = list_images(args.image_dir, args.recursive)
    if args.max_images > 0:
        paths = paths[: args.max_images]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} weight={args.weight} n={len(paths)}")
    net = None

    manifest = []
    for path in track(paths, "提取线场", total=len(paths)):
        relative = path.relative_to(args.image_dir)
        npy_path = args.output_dir / relative.with_suffix("") / "df.npy"
        cache = npy_path.with_name("cache.json")
        identity = {"image": stamp(path), "weight": stamp(args.weight)}
        if not args.overwrite and cache_hit(
            cache,
            identity,
            [
                npy_path.with_name(name)
                for name in (
                    "df.npy",
                    "line_level.npy",
                    "vis_df.jpg",
                    "vis_angle.jpg",
                    "vis_field.jpg",
                )
            ],
        ):
            height, width = np.load(npy_path, mmap_mode="r").shape
            metadata = {
                "input_path": str(relative),
                "width": int(width),
                "height": int(height),
                "elapsed_seconds": 0.0,
                "error": "",
                "skipped": True,
            }
        else:
            if net is None:
                net = load_model(args.weight, device)
            try:
                metadata = process_image(
                    net, path, relative, args.output_dir, device
                )
                write_cache(cache, identity)
            except Exception as exc:
                metadata = {
                    "input_path": str(relative),
                    "width": 0,
                    "height": 0,
                    "elapsed_seconds": 0.0,
                    "error": repr(exc),
                    "skipped": False,
                }
                print(f"ERROR {relative}: {exc}", flush=True)
        manifest.append(metadata)

    manifest_path = args.output_dir / "manifest.csv"
    hits = sum(bool(row.get("skipped")) for row in manifest)
    print(f"cache hit output_dir: {hits}/{len(manifest)}", flush=True)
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
    errors = sum(1 for row in manifest if row["error"])
    print(f"完成: {len(paths)} 张，errors={errors}，output={args.output_dir}")

    if errors or not paths:
        raise SystemExit("图像为空或线场提取失败，请检查 manifest.csv")


if __name__ == "__main__":
    main()
