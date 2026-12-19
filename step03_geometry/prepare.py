"""将 Hypersim 第 0 台相机的位姿、光轴深度和帧索引导出到独立目录。"""

import argparse
import json

import h5py
import numpy as np

from ASL_pipeline import paths
from ASL_pipeline.cache import cache_hit, stamp, write_cache
from ASL_pipeline.progress import track
from runners.hypersim.Hypersim import Hypersim, raydepth2depth


def main():
    """按真实帧号取相机，避免文件序列缺帧时后续位姿整体错位。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    scene = Hypersim(str(paths.SCENE.parent))
    scene.set_scene_id(paths.SCENE.name)
    translations, rotations = scene.load_cameras(cam_id=0)
    k = Hypersim.default_K
    records = []
    hits = 0
    images = sorted(paths.IMAGES.glob("frame.*.color.jpg"))
    for image in track(images, "导出几何", total=len(images)):
        stem = image.stem
        index = int(stem.split(".")[1])
        target = paths.GEOMETRY / stem
        depth_path = target / "depth_z.npy"
        frame_path = target / "frame.json"
        depth = paths.DEPTH / f"frame.{index:04d}.depth_meters.hdf5"
        cache = target / "cache.json"
        identity = {
            "depth": stamp(depth),
            "K": k.tolist(),
            "R": rotations[index].tolist(),
            "t": translations[index].tolist(),
        }
        if not args.overwrite and cache_hit(
            cache, identity, [depth_path, frame_path]
        ):
            hits += 1
            records.append(
                dict(stem=stem, frame_index=index, image_name=image.name)
            )
            continue
        with h5py.File(depth, "r") as file:
            ray = np.asarray(file["dataset"], dtype=np.float64)
        if ray.shape != (Hypersim.default_h, Hypersim.default_w):
            raise ValueError(f"{depth} 深度分辨率与相机不符")
        # Hypersim 给出的射线长度不能直接代入针孔模型。
        z = raydepth2depth(ray, k, ray.shape).astype(np.float32)
        target.mkdir(parents=True, exist_ok=True)
        frame = dict(
            stem=stem,
            image_name=image.name,
            K=k.tolist(),
            R=rotations[index].tolist(),
            t=translations[index].tolist(),
            convention="cam_from_world, meters",
        )
        np.save(depth_path, z)
        frame_path.write_text(json.dumps(frame, indent=2), encoding="utf-8")
        write_cache(cache, identity)
        records.append(
            dict(stem=stem, frame_index=index, image_name=image.name)
        )
    print(f"cache hit geometry: {hits}/{len(images)}", flush=True)
    if not records:
        raise FileNotFoundError(paths.IMAGES)
    # 投票缓存使用索引时间戳，复用几何数据时不要刷新它。
    index_path = paths.GEOMETRY / "index.json"
    content = json.dumps({"frames": records}, indent=2)
    if (
        not index_path.is_file()
        or index_path.read_text(encoding="utf-8") != content
    ):
        index_path.write_text(content, encoding="utf-8")
    print(f"已对齐 {len(records)} 帧，输出到 {paths.GEOMETRY}")


if __name__ == "__main__":
    main()
