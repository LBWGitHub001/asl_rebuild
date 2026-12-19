"""集中管理 Hypersim 输入和分阶段输出，运行时不依赖旧实验目录。"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCENE = Path(os.getenv("ASL_SCENE", ROOT.parent / "data/ai_001_001")).resolve()
IMAGES = SCENE / "images/scene_cam_00_final_preview"
DEPTH = SCENE / "images/scene_cam_00_geometry_hdf5"
OUTPUT = Path(os.getenv("ASL_OUTPUT", ROOT / "output")).resolve()
FIELDS = OUTPUT / "01_fields"
ASL = OUTPUT / "02_asl"
GEOMETRY = OUTPUT / "03_geometry"
VOTES = OUTPUT / "04_votes"
ASSOCIATION = OUTPUT / "05_association"
FIT = OUTPUT / "06_fit"
SIMULATION = OUTPUT / "07_simulation"
