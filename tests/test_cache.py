"""验证阶段缓存的命中、收编和身份失效。"""

from ASL_pipeline.cache import cache_hit, skip_if_cached, write_cache


def test_cache_adopts_existing_outputs(tmp_path):
    """没有 cache.json 但产物齐全时，应收编并命中。"""
    product = tmp_path / "arcs.json"
    product.write_text("{}", encoding="utf-8")
    cache_path = tmp_path / "cache.json"
    identity = {"stage": "6", "scene": "ai_001_001"}
    assert cache_hit(cache_path, identity, [product])
    assert cache_path.is_file()
    assert cache_hit(cache_path, identity, [product])


def test_cache_misses_when_identity_changes(tmp_path):
    """参数变化后旧缓存失效。"""
    product = tmp_path / "votes"
    product.mkdir()
    cache_path = tmp_path / "cache.json"
    write_cache(cache_path, {"vote_thresh": 5})
    assert not cache_hit(cache_path, {"vote_thresh": 4}, [product])


def test_skip_if_cached_respects_overwrite(tmp_path):
    """指定 overwrite 时即使缓存有效也要重算。"""
    product = tmp_path / "clusters.npz"
    product.write_bytes(b"npz")
    cache_path = tmp_path / "cache.json"
    identity = {"stage": "5"}
    write_cache(cache_path, identity)
    assert skip_if_cached(False, cache_path, identity, [product], "assoc")
    assert not skip_if_cached(True, cache_path, identity, [product], "assoc")


def test_incomplete_cache(tmp_path):
    """缓存记录损坏或产物缺失时不得跳过计算。"""
    record = tmp_path / "cache.json"
    product = tmp_path / "plane.npz"
    product.touch()
    record.write_text("{", encoding="utf-8")
    assert not cache_hit(record, {}, [product])
    write_cache(record, {})
    assert not cache_hit(record, {}, [product, tmp_path / "missing.json"])


def test_simulation_cache_split(tmp_path, monkeypatch):
    """替换耗时的求解器，验证切换仿真模式及缺图时的缓存边界。"""
    import sys

    from ASL_pipeline.step07_simulation import simulate_short_arcs as sim

    calls = []

    def grid(repeats, jobs):
        calls.append(("grid", repeats, jobs))
        for name in ("scores.json", "summary.json"):
            (tmp_path / name).touch()

    def real():
        calls.append("real")
        (tmp_path / "real.png").touch()

    monkeypatch.setattr(sim, "OUT", tmp_path)
    monkeypatch.setattr(sim, "_grid", grid)
    monkeypatch.setattr(sim, "_real_examples", real)
    monkeypatch.setattr(
        sim, "_examples", lambda _: (tmp_path / "comparison.png").touch()
    )
    monkeypatch.setattr(sys, "argv", ["sim", "--synthetic-only", "--jobs", "1"])
    sim.main()
    monkeypatch.setattr(sys, "argv", ["sim", "--jobs", "2"])
    sim.main()
    sim.main()
    assert calls == [("grid", 1, 1), "real"]
    (tmp_path / "real.png").unlink()
    sim.main()
    assert calls == [("grid", 1, 1), "real", "real"]
    monkeypatch.setattr(sys, "argv", ["sim", "--jobs", "2", "--repeats", "2"])
    sim.main()
    assert calls[-1] == ("grid", 2, 2)
