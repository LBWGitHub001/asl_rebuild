# ASL 多视角三维椭圆弧与直线段重建

默认从 Hypersim 原图、深度和相机轨迹开始，输出世界坐标系中的椭圆弧和有限直线段。每一步独立运行，统一入口是 [run.py](run.py)。[数学公式和图解](docs/ASL_to_fit.md) 说明投票、射线求交和四种初值如何选优。

![第 68 帧从原图到距离场和方向场](docs/figures/fields68.jpg)

**读图路线**　先跟着第 68 帧的洗手盆外沿，看它如何从图像边缘变为跨帧三维簇。再看[墙角误连的纠正过程](ASL_pipeline/step06_fit/README.md#末端拟合优度与分割)，了解为什么多视角投票通过后还要检查拟合优度。配图来自默认场景 `ai_001_001`，重新分组后簇号可能变化。

## 分步说明

从下表点进各步，查看输入、算法、输出和检查方法。图中两支均已实现。两类特征共用相机几何，各自投票、关联和拟合。第 7 步可独立运行。

```mermaid
flowchart LR
    I[原图] --> F[1 线场] --> A[2 ASL 与普通线]
    G[3 位姿与深度] --> V[4 弧像素投票]
    A -->|弧组| V --> C[5 弧簇关联] --> E[6 椭圆弧]
    A -->|非 ASL 线段| L[4 直线投票]
    G --> L --> T[5 直线关联] --> S[6 有限线段]
    E --> D[长度筛选]
    S --> D
    D --> Q{F1 低于 0.70}
    Q -->|是| B[尝试两条直线并检查增益]
    Q -->|否| R[最终结果]
    B -->|替换或回退| R
    H[7 短弧仿真] -.评估.-> E
```

| 分步文档 | 关键问题 |
|---|---|
| [01 线场](ASL_pipeline/step01_fields/README.md) | 距离和方向怎样对应原图像素？ |
| [02 二维检测](ASL_pipeline/step02_asl/README.md) | 哪些区域成为普通线，怎样查回像素？ |
| [03 相机几何](ASL_pipeline/step03_geometry/README.md) | 射线长度怎样转成世界坐标？ |
| [04 多视角投票](ASL_pipeline/step04_votes/README.md) | 一次有效投票需要通过哪些检验？ |
| [05 三维关联](ASL_pipeline/step05_association/README.md) | 局部编号怎样关联成跨帧的三维簇？ |
| [06 参数拟合](ASL_pipeline/step06_fit/README.md) | 如何确定弧的范围和直线的两个端点？ |
| [07 仿真验证](ASL_pipeline/step07_simulation/README.md) | 怎样分辨曲线贴合与参数恢复？ |

## 运行

从本仓库根目录启动。目录名可以自行更改，保留内部的 `ASL_pipeline/` 包即可。无需安装 LIMAP 或手动设置 `PYTHONPATH`。在其他工作目录也可以用 `python /path/to/asl_rebuild/run.py 1`。

1. 在 Python 环境中执行 `python -m pip install -r requirements.txt`。已有依赖齐全的环境可以直接使用。
2. 将 Hypersim 场景放在 `data/ai_001_001/`，其下应含 `_detail/` 和 `images/`。其他路径用 `ASL_SCENE` 指定到场景目录。
3. 将 DeepLSD 权重放在 `weights/deeplsd_md.tar`。只运行第 1 步时也可传 `--weight 路径`。
4. 可选的 SAM2 实例掩码放在 `output/semantic/npy/`。更换场景时同步切换 `ASL_OUTPUT`，避免同名帧误用旧掩码。

数据、权重与输出均不随 Git 分发。先验证一帧，再运行完整流程。

```bash
python run.py 1 --max-images 1
python run.py 1-6 --no-window
python run.py 6 --region 64
```

省略步骤默认执行 1–6 并打开 Open3D。传入单个编号只运行该步，连续范围如 `4-6` 复用已有的上游结果。默认流程会先拟合直线再拟合弧，最后的窗口同时画出椭圆弧和三维直线。各阶段默认读取缓存：产物齐全且输入身份未变时直接跳过。需要重算时加 `--overwrite`。除 `--jobs` 和 `--overwrite` 外，附加参数传给最后一步，用 `python run.py 6 --help` 查看。第 6 步的 `--region` 指定初始显示的簇，仍会拟合全部簇。

| 步骤与源码 | 输入及处理 | 默认输出（相对 output） |
|---|---|---|
| [1 线场](ASL_pipeline/step01_fields/infer_deeplsd.py) | 原始 RGB → DeepLSD 距离和方向 | `01_fields/<帧>/df.npy, line_level.npy` |
| [2 弧支撑线段](ASL_pipeline/step02_asl/extract_asl_deeplsd.py) | 线场 → 普通直线、弧支撑线段和弧组 | `02_asl/<帧>/region.npy, asl_groups.json, asl_segments.csv` |
| [3 相机与深度](ASL_pipeline/step03_geometry/prepare.py) | 相机轨迹、射线长度 → 世界到相机位姿和光轴深度 | `03_geometry/index.json` 和各帧的 `frame.json, depth_z.npy` |
| [4 跨帧投票](ASL_pipeline/step04_votes/match_arc_pixels.py) | 第 2、3 步 → 深度一致、像素往返验证，保留至少 5 票 | `04_votes/all/votes/` 和 `summary.json` |
| [5 三维关联](ASL_pipeline/step05_association/assoc_arc_pixels.py) | 投票像素 → 8 mm 体素覆盖关联、[冲突裁决](ASL_pipeline/step05_association/assoc_arc_regions.py) | `05_association/clusters.npz, lookup.json, conflicts.json` |
| [6 拟合](ASL_pipeline/step06_fit/fit_assoc_ellipses.py) | 多视角平面、四种初值优化与双向距离选优 | `06_fit/arcs.json` 或 `planes.json` |
| [7 独立仿真](ASL_pipeline/step07_simulation/simulate_short_arcs.py) | 360 组受控仿真，可附加真实簇对照 | `07_simulation/scores.json, summary.json, comparison.png, real.png` |

### 并行与缓存

`python run.py 1-6 --jobs 8 --no-window` 会把并行度传给所有支持的阶段。第 4 步按帧对、第 5 步按帧反投影、第 6 步按弧簇使用线程池，默认最多 8 线程。增量关联和冲突裁决保持原有顺序。直线拟合和仿真沿用进程池，默认分别为 8 和 6 个进程。`--jobs 1` 用于串行对照，改变并行度不会使缓存失效。

前 3 步逐帧复用结果。第 4–6 步按分支检查上游文件的路径、大小及修改时间。椭圆和平面拟合还保存 `*.hits.npz`，缓存命中时仍可查看射线交点。升级后旧缓存可能需要重算一次。沿用原有兼容策略，缺少缓存记录但产物齐全时会按当前参数登记。旧结果的来源不明确时请用 `--overwrite`。

| 阶段 | 缓存位置与复用范围 |
|---|---|
| 1–3 | 各帧目录的 `cache.json`，只处理未命中的帧 |
| 2 单独执行 | `cache_lines.json`、`cache_vis.json`、`cache_compare.json` 分别记录独立直线、重画和跨帧对照 |
| 4–5 | 每个弧或直线分支独立使用 `cache.json`，投票额外核对清单中的每帧票图 |
| 6 | `cache.json`、`cache_planes.json`、`cache_lines.json` 分别管理弧、平面和直线 |
| 7 | `cache.json` 管理合成实验，`cache_real.json` 管理真实簇对照，两者独立更新 |
| 查看器 | PLY 旁的 `*.vote.cache.json` 或 `*.assoc.cache.json`，命中后直接读取点云，`--no-window` 跳过重复导出 |

### 单独运行直线重建

已有第 1–3 步的结果时，运行 `python run.py lines --no-window --jobs 8`。连续范围 `4-6` 则依次执行 `4-lines → 4 → 5-lines → 5 → 6-lines → 6`。单独指定 `4`、`5` 或 `6` 只计算弧分支。

| 单步 | 输入 | 输出（相对 `output/`） |
|---|---|---|
| [4-lines](ASL_pipeline/step04_votes/match_line_pixels.py) | 同源普通线区域图、相机与深度 | `04_votes/lines/votes/` |
| [5-lines](ASL_pipeline/step05_association/assoc_line_pixels.py) | 票图、局部编号、相机与深度 | `05_association/lines/` 下的 `clusters.npz`、`lookup.json` 和 `conflicts.json` |
| [6-lines](ASL_pipeline/step06_fit/fit_assoc_lines.py) | 三维簇、索引、二维端点、有效像素与位姿 | `06_fit/lines.json`、`lines_cloud.ply`，有线段时另写 `lines.ply` |

`--overwrite` 传给所选范围的所有计算步骤。缓存只核对各阶段登记的输入和参数。手动替换同名区域图或修改算法后，请从受影响的步骤开始重算。只改了直线拟合时可用 `python run.py 6-lines --overwrite --jobs 8 --no-window`。

## 普通直线和 ASL

第 2 步默认保留两套结果。**同源直线**来自 ASL 区域生长中未通过弧判定、但通过密度和 NFA 检验的区域。它们与 ASL 共享第 1 步的场和同一轮生长，使用单独的细化掩膜。未进入最终弧组的 ASL 不会自动变成普通线。

```bash
python run.py 2 --native-only
python run.py compare-lines
```

第一条命令跳过独立检测器。每帧的 `non_asl_segments.csv` 保存全部合格线段，`non_asl_region.npy` 中 0 表示背景，正数对应 CSV 的 id。`vis_non_asl.jpg` 只画普通线，`vis_asl_native.jpg` 叠加橙色弧组和青色普通线。此分支的 `--min-line-length` 只影响叠图。

第二条命令需要已有的独立直线 CSV 和第 3 步的深度位姿。它读取两套结果，对至少 20 px 的线段按相邻帧双向投影，统计通过深度与往返检验后距目标线段不超过 2 px 的比例，写入 `02_asl/line_comparison.json`。比较时请保持独立分支的长度阈值为 20 px。

**独立直线**从第 1 步的缓存场另行检测。已有 ASL 结果时只需运行下面的命令。第二条适用于已取得作者源码的科研场景，具体差异和 98 帧对照见 [MPG-LSD 调研](docs/MPG_LSD.md)。

```bash
python run.py 2 --lines-only --min-line-length 20
python run.py 2 --lines-only --mpg-source output/research/MPG-LSD/mpglsd.c
```

每帧的 `straight_segments.csv` 记录零基像素端点、长度、来源及弧重叠率，`straight.json` 记录数量。`vis_straight.jpg` 只画普通线，`vis_combined.jpg` 同时画出青色 DeepLSD、绿色 MPG-LSD 和橙色 ASL。第 4–6 步的直线分支使用同源普通线，独立检测结果仅用于对照。两条命令会覆盖相同的普通线输出。

## 最终筛选

长度筛选后默认[评价拟合优度并尝试分割低分簇](ASL_pipeline/step06_fit/README.md#末端拟合优度与分割)。运行 `python run.py filter --no-split` 可对照仅按长度筛选的结果。

默认展示 `output/06_fit/filtered/quality/` 中的结果。读取时检查 `arcs.json` 的 `status`，值为 `split` 的记录含两条直线。普通直线分支的结果在同目录的 `lines.json`。

第 6 步默认保留三维长度至少 8 cm 的直线段和椭圆弧。用 `python run.py filter` 单独看筛选后的曲线，追加 `--min-length 0.10` 改为 10 cm，或用 `--filter none` 查看原始结果。筛选结果与原始拟合分开保存，详见[长度筛选](ASL_pipeline/step06_fit/README.md#拟合后的短段筛选)。

## 检查中间结果

```bash
python run.py votes
python run.py clusters
python run.py votes-lines --no-window
python run.py clusters-lines --no-window
python run.py 6-lines --no-window --jobs 8
python run.py 6 --plane-only --region 18
python run.py 7 --jobs 6 --repeats 1
python run.py 7 --synthetic-only
python -m pytest -q tests
```

弧和直线查看器都支持 `--no-window` 导出 PLY。直线投票点云写到 `04_votes/lines/vote_cloud.ply`，直线簇写到 `05_association/lines/clusters.ply`，拟合线段写到 `06_fit/lines.ply`。拟合窗口中 **N / B** 切换簇，**A** 还原全景，**空格** 切换点云和曲线，**P** 查看平面，**I** 对比获胜候选优化前后。`arcs.json` 内 `selected` 记录获胜方法，`candidate_loss_mm` 是两个方向的平均距离之和。位姿和半轴以米计，参数角以弧度计。各阶段在 stderr 打印进度条。

## 数据与复现

[paths.py](ASL_pipeline/paths.py) 默认指向仓库内的 `data/ai_001_001` 和本目录的 `output/`。设置环境变量 `ASL_SCENE` 可指定另一个同格式场景，`ASL_OUTPUT` 可指定独立输出根目录。切换数据或分辨率时请使用新的输出目录，避免复用旧线场。当前相机为 Hypersim 的 cam_00，原图 1024 × 768；第 3 步使用内置 [Hypersim 读取器](ASL_pipeline/step03_geometry/hypersim.py)。仿真的真实对照使用 #57、#64、#98，其他场景建议使用 `--synthetic-only`。

默认使用全帧投票，专项语义匹配、GoIA 和凸弧图实验留在原目录。第 2 步默认启用 [ASL 分组语义检验](ASL_pipeline/step02_asl/README.md#asl-分组语义检验)，优先使用输出目录的 SAM2 掩码。缺少掩码时按几何分组。第二步沿用 Lu 等人的 Arc-Support Line Segments 实现，保留了 [原授权说明](ASL_pipeline/step02_asl/CC-BY-SA-NC-license.txt)。
