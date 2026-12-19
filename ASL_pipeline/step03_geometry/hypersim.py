"""直接从 Hypersim 的场景元数据读取 cam_00 位姿和米制深度。"""

import csv
from pathlib import Path

import h5py
import numpy as np

HEIGHT, WIDTH = 768, 1024
_FOCAL = WIDTH / (2 * np.tan(np.pi / 6))
K = np.array([[_FOCAL, 0, WIDTH / 2], [0, _FOCAL, HEIGHT / 2], [0, 0, 1]])


def load_cameras(scene: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取相机中心和朝向，转换为世界到相机的外参。

    Args:
        scene: 包含 _detail 子目录的 Hypersim 场景。

    Returns:
        按关键帧索引排列的平移向量（米）和旋转矩阵。

    Raises:
        ValueError: 缺少有效的单位比例或相机数组形状不匹配。
    """
    detail = scene / "_detail"
    metadata = detail / "metadata_scene.csv"
    with metadata.open(encoding="utf-8", newline="") as stream:
        params = {
            r["parameter_name"]: r["parameter_value"]
            for r in csv.DictReader(stream)
        }
    scale = float(params.get("meters_per_asset_unit", "nan"))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{metadata} 缺少有效的 meters_per_asset_unit")

    camera = detail / "cam_00"
    with h5py.File(camera / "camera_keyframe_positions.hdf5", "r") as file:
        centers = np.asarray(file["dataset"], dtype=np.float32)
    with h5py.File(camera / "camera_keyframe_orientations.hdf5", "r") as file:
        axes = np.asarray(file["dataset"], dtype=np.float32)
    if centers.shape != (len(axes), 3) or axes.shape != (len(axes), 3, 3):
        raise ValueError(f"{camera} 相机位置和朝向数组不匹配")
    # 朝向的列是相机轴在世界系中的方向。转置后翻转 Y、Z，
    # 将向上、向后为正的坐标转换为图像向下、光轴向前为正。
    rotations = axes.transpose(0, 2, 1).copy()
    rotations[:, 1:, :] *= -1
    translations = -rotations @ (centers * scale)[..., None]
    return translations[..., 0], rotations


def depth_factors() -> np.ndarray:
    """返回默认内参下每个像素的单位光轴深度对应的射线长度。

    Returns:
        形状为 (768, 1024) 的无量纲系数，供同一相机各帧复用。
    """
    v, u = np.ogrid[:HEIGHT, :WIDTH]
    return np.sqrt(
        1 + ((u - K[0, 2]) / K[0, 0]) ** 2 + ((v - K[1, 2]) / K[1, 1]) ** 2
    )
