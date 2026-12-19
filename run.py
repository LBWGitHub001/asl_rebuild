"""运行 ASL 主流程、单个阶段或查看器。单步命令的其余参数直接传给该阶段。"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

STAGES = {
    "filter": "step06_fit.filter_features",
    "1": "step01_fields.infer_deeplsd",
    "2": "step02_asl.extract_asl_deeplsd",
    "3": "step03_geometry.prepare",
    "4": "step04_votes.match_arc_pixels",
    "5": "step05_association.assoc_arc_pixels",
    "6": "step06_fit.fit_assoc_ellipses",
    "7": "step07_simulation.simulate_short_arcs",
    "4-lines": "step04_votes.match_line_pixels",
    "5-lines": "step05_association.assoc_line_pixels",
    "6-lines": "step06_fit.fit_assoc_lines",
    "compare-lines": "step02_asl.evaluate_lines",
    "votes": "step04_votes.view_vote",
    "clusters": "step05_association.view_assoc",
    "votes-lines": "step04_votes.view_vote",
    "clusters-lines": "step05_association.view_assoc",
}
WINDOW_STEPS = {
    "filter",
    "6",
    "6-lines",
    "votes",
    "clusters",
    "votes-lines",
    "clusters-lines",
}
CACHE_STEPS = {
    *WINDOW_STEPS,
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "4-lines",
    "5-lines",
    "6-lines",
    "compare-lines",
}


def main():
    """运行连续阶段时隔离进程，及时释放显存，并在首个失败环节停止。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        nargs="?",
        default="1-6",
        help=(
            "1 至 7、filter、连续范围（如 4-6）、compare-lines、"
            "votes、clusters、votes-lines 或 clusters-lines"
        ),
    )
    parser.add_argument(
        "options", nargs=argparse.REMAINDER, help="传给最后一步的参数"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="忽略各阶段缓存并重算",
    )
    args = parser.parse_args()
    overwrite = args.overwrite or "--overwrite" in args.options
    if args.step == "lines":
        steps = ["4-lines", "5-lines", "6-lines"]
    elif args.step in STAGES:
        steps = [args.step]
    else:
        start, _, end = args.step.partition("-")
        if (
            start not in STAGES
            or end not in STAGES
            or not (start.isdigit() and end.isdigit() and start <= end)
        ):
            parser.error("范围必须为 1 到 7 之间的升序步骤")
        steps = [str(i) for i in range(int(start), int(end) + 1)]
        # 连续流程包含第 4–6 步时，自动在对应弧步骤前运行同源普通直线重建。
        expanded = []
        for s in steps:
            if s in ("4", "5", "6"):
                expanded.append(f"{s}-lines")
            expanded.append(s)
        steps = expanded
    # 将并行度传给范围内支持它的阶段，其他选项仍只传给最后一步。
    shared = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    shared.add_argument("--jobs", type=int)
    workers, args.options = shared.parse_known_args(args.options)
    parallel_steps = {"4", "5", "6", "4-lines", "5-lines", "6-lines", "7"}
    if workers.jobs is not None and (
        workers.jobs < 1 or parallel_steps.isdisjoint(steps)
    ):
        parser.error("--jobs 需要正整数，且所选流程须包含并行步骤")
    env = os.environ.copy()
    # 多视角问题由大量小矩阵构成，限制 BLAS 线程以免和仿真进程争抢资源。
    env["OPENBLAS_NUM_THREADS"] = "1"
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root), env.get("PYTHONPATH")])
    )
    n_steps = len(steps)
    for index, step in enumerate(steps, 1):
        module = "ASL_pipeline." + STAGES[step]
        filled = int(28 * index / n_steps)
        bar = "#" * filled + "-" * (28 - filled)
        print(
            f"\r流程 [{bar}] {index}/{n_steps} [{step}] {module}",
            flush=True,
        )
        options = list(args.options) if step == steps[-1] else []
        options = [item for item in options if item != "--overwrite"]
        if workers.jobs is not None and step in parallel_steps:
            options.extend(["--jobs", str(workers.jobs)])
        if overwrite and step in CACHE_STEPS:
            options.append("--overwrite")
        if step in ("votes-lines", "clusters-lines"):
            options = ["--lines", *options]
        # 连续流程的中间可视化步骤只导出文件，避免窗口打断后续计算。
        if step != steps[-1] and step in WINDOW_STEPS:
            options.append("--no-window")
        cmd = [sys.executable, "-m", module, *options]
        result = subprocess.run(cmd, env=env, check=False)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
