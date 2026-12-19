"""增量关联：新增、合并与冲突记录。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from ASL_pipeline.step05_association.assoc_arc_pixels import apply_vote_mask
from ASL_pipeline.step05_association.assoc_arc_regions import (
    VOXEL_M,
    adjudicate_and_regroup,
    run_incremental,
    voxel_means,
    write_assoc,
)

VOXEL = 0.008
TAU = 0.6
SEP = 0.03


def _line(x0: float, x1: float, n: int = 80) -> np.ndarray:
    xs = np.linspace(x0, x1, n)
    return np.column_stack((xs, np.zeros(n), np.zeros(n)))


def _lift(local_ids: list[int], clouds: list[np.ndarray]) -> dict:
    xyz = np.vstack(clouds)
    local = np.concatenate(
        [
            np.full(c.shape[0], gid, dtype=np.int32)
            for gid, c in zip(local_ids, clouds, strict=False)
        ]
    )
    u_px = np.arange(xyz.shape[0], dtype=np.int32)
    v_px = np.zeros(xyz.shape[0], dtype=np.int32)
    return {"u": u_px, "v": v_px, "xyz": xyz, "local_id": local}


def _frames(*stems: str) -> list[dict]:
    return [{"stem": name} for name in stems]


def test_truncated_arcs_merge_to_one_cluster() -> None:
    """长弧视角之后的两段截断短弧并进同一簇，不记冲突。"""
    lifts = {
        "a": _lift([0], [_line(0.0, 1.0)]),
        "b": _lift([1, 2], [_line(0.0, 0.25), _line(0.75, 1.0)]),
    }
    state = run_incremental(_frames("a", "b"), lifts, TAU, VOXEL, SEP)
    assert len(state["clusters"]) == 1
    assert len(state["conflicts"]) == 0
    assert state["lookup"][("a", 0)] == 0
    assert state["lookup"][("b", 1)] == 0
    assert state["lookup"][("b", 2)] == 0


def test_long_arc_covering_two_clusters_is_merge_conflict() -> None:
    """新视角一条长弧同时盖住两个已有不相交簇，只记合并冲突。"""
    lifts = {
        "a": _lift([0, 1], [_line(0.0, 0.2), _line(1.0, 1.2)]),
        "b": _lift([7], [_line(0.0, 1.2)]),
    }
    state = run_incremental(_frames("a", "b"), lifts, TAU, VOXEL, SEP)
    assert len(state["clusters"]) == 2
    assert ("b", 7) not in state["lookup"]
    types = [row["type"] for row in state["conflicts"]]
    assert types == ["merge"]
    assert set(state["conflicts"][0]["region3d"]) == {0, 1}
    assert state["conflicts"][0]["verified_3d"] is True
    adjudicate_and_regroup(state, lifts, TAU, VOXEL, SEP)
    assert state["conflicts"][0]["decision"] == "split"
    assert len(state["clusters"]) == 2
    assert ("b", 7) not in state["lookup"]


def test_separated_arcs_on_one_cluster_is_split_conflict() -> None:
    """已有簇 internally 断开，新视角两条分离弧都对上它，只记分割冲突。"""
    seed = np.vstack((_line(0.0, 0.15), _line(1.0, 1.15)))
    lifts = {
        "a": _lift([0], [seed]),
        "b": _lift([3, 4], [_line(0.0, 0.15), _line(1.0, 1.15)]),
    }
    state = run_incremental(_frames("a", "b"), lifts, TAU, VOXEL, SEP)
    assert len(state["clusters"]) == 1
    assert ("b", 3) not in state["lookup"]
    assert ("b", 4) not in state["lookup"]
    types = [row["type"] for row in state["conflicts"]]
    assert types == ["split"]
    assert state["conflicts"][0]["local_ids"] == [3, 4]
    assert state["conflicts"][0]["region3d"] == [0]
    assert state["conflicts"][0]["verified_3d"] is True
    assert "3" in state["conflicts"][0]["cover"]
    assert "4" in state["conflicts"][0]["cover"]


def test_write_assoc_dumps_lookup_and_conflicts() -> None:
    """写出双向表、簇点和带三维验证字段的冲突记录。"""
    lifts = {
        "a": _lift([0, 1], [_line(0.0, 0.2), _line(1.0, 1.2)]),
        "b": _lift([7], [_line(0.0, 1.2)]),
    }
    state = run_incremental(_frames("a", "b"), lifts, TAU, VOXEL, SEP)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    group_map = np.full((8, 8), -1, dtype=np.int32)
    frames = [
        {"stem": "a", "image": image, "group_map": group_map},
        {"stem": "b", "image": image, "group_map": group_map},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        write_assoc(out_dir, state, frames, TAU, VOXEL, SEP)
        payload = json.loads(
            (out_dir / "conflicts.json").read_text(encoding="utf-8")
        )
        assert payload["n_conflicts"] == 1
        assert payload["n_clusters"] == 2
        assert payload["conflicts"][0]["type"] == "merge"
        assert payload["conflicts"][0]["verified_3d"] is True
        lookup = json.loads(
            (out_dir / "lookup.json").read_text(encoding="utf-8")
        )
        assert lookup["to_3d"]["a|0"] == 0
        assert lookup["to_3d"]["a|1"] == 1
        assert "b|7" not in lookup["to_3d"]
        cloud = np.load(out_dir / "clusters.npz")
        assert cloud["xyz"].shape[0] > 0
        assert (out_dir / "vis_cluster" / "a.jpg").is_file()
        assert (out_dir / "vis_cluster" / "b.jpg").is_file()


def test_apply_vote_mask_keeps_only_voted_pixels() -> None:
    """无票像素从组号图里拿掉，有票位置保留原组号。"""
    group_map = np.array([[0, 0], [1, -1]], dtype=np.int32)
    votes = np.array([[5, 0], [2, 9]], dtype=np.int32)
    masked = apply_vote_mask(group_map, votes)
    assert masked.tolist() == [[0, -1], [1, -1]]
    assert group_map[0, 1] == 0


def test_adjudicate_merge_votes_win() -> None:
    """多种视角看见一条长弧盖住两段，合并票更多则并成一簇。"""
    lifts = {
        "a": _lift([0, 1], [_line(0.0, 0.2), _line(1.0, 1.2)]),
        "b": _lift([7], [_line(0.0, 1.2)]),
        "c": _lift([8], [_line(0.0, 1.2)]),
    }
    state = run_incremental(_frames("a", "b", "c"), lifts, TAU, VOXEL, SEP)
    adjudicate_and_regroup(state, lifts, TAU, VOXEL, SEP)
    assert all(row["decision"] == "merge" for row in state["conflicts"])
    assert (
        state["conflicts"][0]["merge_votes"]
        > state["conflicts"][0]["split_votes"]
    )
    assert len(state["clusters"]) == 1
    assert state["lookup"][("b", 7)] == 0
    assert state["lookup"][("c", 8)] == 0
    assert state["lookup"][("a", 0)] == 0
    assert state["lookup"][("a", 1)] == 0


def test_adjudicate_split_votes_win() -> None:
    """多种视角看见两段分离短弧，分割票更多则裂成两簇。"""
    seed = np.vstack((_line(0.0, 0.15), _line(1.0, 1.15)))
    lifts = {
        "a": _lift([0], [seed]),
        "b": _lift([3, 4], [_line(0.0, 0.15), _line(1.0, 1.15)]),
        "c": _lift([5, 6], [_line(0.0, 0.15), _line(1.0, 1.15)]),
    }
    state = run_incremental(_frames("a", "b", "c"), lifts, TAU, VOXEL, SEP)
    adjudicate_and_regroup(state, lifts, TAU, VOXEL, SEP)
    assert all(row["decision"] == "split" for row in state["conflicts"])
    assert len(state["clusters"]) == 2
    assert state["lookup"][("b", 3)] != state["lookup"][("b", 4)]
    assert ("c", 5) in state["lookup"]
    assert ("c", 6) in state["lookup"]


def test_adjudicate_tie_goes_split() -> None:
    """合并票与分割票相等则走分割，两簇保持分开。"""
    lifts = {
        "a": _lift([0, 1], [_line(0.0, 0.2), _line(1.0, 1.2)]),
        "b": _lift([7], [_line(0.0, 1.2)]),
    }
    state = run_incremental(_frames("a", "b"), lifts, TAU, VOXEL, SEP)
    adjudicate_and_regroup(state, lifts, TAU, VOXEL, SEP)
    assert (
        state["conflicts"][0]["merge_votes"]
        == state["conflicts"][0]["split_votes"]
    )
    assert state["conflicts"][0]["decision"] == "split"
    assert len(state["clusters"]) == 2
    assert ("b", 7) not in state["lookup"]


def test_voxel_means_keeps_world_coordinates() -> None:
    """显示点是原始世界坐标均值，不是体素格子中心。"""
    pts = np.array(
        [[0.001, 0.002, 0.003], [0.002, 0.002, 0.003]], dtype=np.float64
    )
    ijk, xyz = voxel_means(pts, VOXEL_M)
    assert ijk.shape[0] == 1
    np.testing.assert_allclose(xyz[0], pts.mean(axis=0))
    center = (ijk[0].astype(np.float64) + 0.5) * VOXEL_M
    assert not np.allclose(xyz[0], center)
