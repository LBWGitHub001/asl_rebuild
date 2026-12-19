"""验证独立仓库的跨目录启动与 Hypersim 坐标约定。"""

import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from ASL_pipeline.step03_geometry import hypersim


def test_entry_outside_repository(tmp_path):
    """不依赖调用者的工作目录、包名或预设的模块搜索路径。"""
    script = Path(__file__).resolve().parents[1] / "run.py"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [sys.executable, str(script), "3", "--help"],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=30,
    )


def test_camera_convention(tmp_path):
    """单位朝向经坐标轴转换后，光轴朝向世界负 Z，位置换算为米。"""
    detail = tmp_path / "_detail"
    camera = detail / "cam_00"
    camera.mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,0.1\n",
        encoding="utf-8",
    )
    for key, data in (
        ("positions", [[10, 20, 30]]),
        ("orientations", [np.eye(3)]),
    ):
        with h5py.File(camera / f"camera_keyframe_{key}.hdf5", "w") as file:
            file["dataset"] = data
    t, r = hypersim.load_cameras(tmp_path)
    np.testing.assert_allclose(r[0], np.diag([1, -1, -1]))
    np.testing.assert_allclose(t[0], [-1, 2, 3])
    factors = hypersim.depth_factors()
    assert factors[384, 512] == 1
    np.testing.assert_allclose(factors[384, 0], 2 / np.sqrt(3))
