"""比较同源普通线和独立直线分支在相邻视角下的像素重复性。"""

import argparse
import csv
import json

import cv2
import numpy as np

from ASL_pipeline import paths
from ASL_pipeline.cache import input_digest, skip_if_cached, stamp, write_cache
from ASL_pipeline.progress import track
from ASL_pipeline.step04_votes import match_arc_pixels as vote


def _read(stem):
    """按统一 20 像素下限生成二值掩膜及距离场。"""
    folder = paths.ASL / stem
    frame = dict(
        pose=vote.load_pose(stem, paths.GEOMETRY),
        depth=np.load(paths.GEOMETRY / stem / "depth_z.npy"),
    )
    with (folder / "straight_segments.csv").open(encoding="utf-8") as stream:
        independent = list(csv.DictReader(stream))
    with (folder / "non_asl_segments.csv").open(encoding="utf-8") as stream:
        native = list(csv.DictReader(stream))
    methods = {
        "native": native,
        "deep": [r for r in independent if r["source"] == "deeplsd"],
        "independent": independent,
    }
    for name, rows in methods.items():
        mask = np.zeros(frame["depth"].shape, np.uint8)
        lengths = np.array([float(r["length_px"]) for r in rows])
        for r in rows:
            if float(r["length_px"]) < 20:
                continue
            xy = (
                np.rint([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
                .astype(int)
                .reshape(2, 2)
            )
            cv2.line(mask, *xy, 1, 1)
        distance = cv2.distanceTransform(
            1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        frame[name] = (
            mask,
            distance,
            [
                len(rows),
                int((lengths >= 20).sum()),
                int((lengths >= 100).sum()),
            ],
        )
    return frame


def main():
    """按第 4 步的深度和往返标准筛选，分别统计各方法 2 px 内的落点。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report_path = paths.ASL / "line_comparison.json"
    identity = {
        "stage": "compare-lines",
        "sources": input_digest(
            (paths.ASL, "*/straight_segments.csv"),
            (paths.ASL, "*/non_asl_segments.csv"),
            (paths.GEOMETRY, "*/frame.json"),
            (paths.GEOMETRY, "*/depth_z.npy"),
        ),
        "index": stamp(paths.GEOMETRY / "index.json"),
    }
    if skip_if_cached(
        args.overwrite,
        paths.ASL / "cache_compare.json",
        identity,
        [report_path],
        "compare lines",
    ):
        print(report_path.read_text(encoding="utf-8"))
        return
    members = vote.list_all_members(paths.GEOMETRY / "index.json")
    totals = {
        name: np.zeros(5, dtype=np.int64)
        for name in ("native", "deep", "independent")
    }
    previous = None
    for item in track(members, "比较直线", total=len(members)):
        current = _read(item["stem"])
        for name, counts in totals.items():
            counts[:3] += current[name][2]
            if previous is None:
                continue
            for source, target in ((previous, current), (current, previous)):
                lift = vote.lift_asl_pixels(dict(source, asl=source[name][0]))
                result = vote.project_roundtrip(source, target, lift, 0.05, 0)
                valid = result["roundtrip"]
                d = target[name][1][
                    result["v_dst"][valid], result["u_dst"][valid]
                ]
                counts[3:] += [len(d), int((d <= 2).sum())]
        previous = current
    summary = {"frames": len(members)}
    for name, counts in totals.items():
        total, kept, long_count, valid, hits = counts.tolist()
        summary[name] = dict(
            total=total,
            over_20=kept,
            over_100=long_count,
            valid=valid,
            hits=hits,
            repeatability=hits / valid if valid else None,
        )
    report = json.dumps(summary, indent=2)
    report_path.write_text(report, encoding="utf-8")
    write_cache(paths.ASL / "cache_compare.json", identity)
    print(report)


if __name__ == "__main__":
    main()
