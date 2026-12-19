"""共享 Open3D 相机锥体。"""

import numpy as np
import open3d as o3d

CAMERA_COLOR = (1.0, 0.0, 0.0)


def frustum_from_pose(payload: dict, scale: float) -> o3d.geometry.LineSet:
    """用 ``K, R, t`` 生成世界坐标下的相机锥体。

    Open3D 的锥体先画在相机坐标，再乘 ``world_from_cam = inv([R|t])``。
    """
    k_mat = np.asarray(payload["K"], dtype=np.float64)
    rotation = np.asarray(payload["R"], dtype=np.float64)
    translation = np.asarray(payload["t"], dtype=np.float64)
    height, width = 768, 1024
    cam_from_world = np.eye(4, dtype=np.float64)
    cam_from_world[:3, :3] = rotation
    cam_from_world[:3, 3] = translation
    frustum = o3d.geometry.LineSet.create_camera_visualization(
        width, height, k_mat, np.eye(4), scale=scale
    )
    frustum.transform(np.linalg.inv(cam_from_world))
    frustum.paint_uniform_color(CAMERA_COLOR)
    return frustum
