"""检验跨帧计算结果、缓存失效和并行调度顺序。"""

import json

import numpy as np
import pytest

from ASL_pipeline.cache import input_digest, vote_products
from ASL_pipeline.parallel import ordered_map
from ASL_pipeline.step04_votes import match_arc_pixels as votes


def test_vote_equivalence():
    """多个线程同时处理指向同一个目标的帧对时，累计票数应保持一致。"""
    frames = [
        dict(
            stem=str(i),
            asl=np.eye(16, dtype=bool),
            depth=np.ones((16, 16)),
            pose=dict(K=np.eye(3), R=np.eye(3), t=np.zeros(3)),
            image=np.zeros((16, 16, 3), dtype=np.uint8),
        )
        for i in range(5)
    ]
    pairs = votes.select_pairs(frames, None)
    serial, parallel = [
        votes.run_matching(frames, pairs, 0.05, 0, True, jobs)
        for jobs in (1, 4)
    ]
    assert serial[0] == parallel[0]
    for key, result in parallel[1].items():
        np.testing.assert_array_equal(result, serial[1][key])
        assert result.max() == 4
    for a, b in zip(serial[2], parallel[2], strict=True):
        assert a[:2] == b[:2]
        np.testing.assert_array_equal(a[2], b[2])


def test_missing_vote(tmp_path):
    """单帧投票文件丢失时，清单能识别不完整的缓存。"""
    folder = tmp_path / "votes"
    folder.mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"frames": [{"stem": "a"}]}), encoding="utf-8"
    )
    target = folder / "a.npy"
    assert target in vote_products(tmp_path)
    before = input_digest((folder, "*.npy"))
    target.touch()
    assert before != input_digest((folder, "*.npy"))


def test_worker_error():
    """读取有序结果时传播任务异常。"""
    with pytest.raises(ZeroDivisionError):
        list(ordered_map(lambda x: 1 / x, [2, 0, 1], 2))
