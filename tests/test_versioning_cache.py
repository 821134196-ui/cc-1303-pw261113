"""MVCC 版本隔离、缓存借用/LRU 淘汰、取消与注册器引用计数测试。"""
import json
import unittest
from pathlib import Path

from pathengine.benchmark import load_sample, sample_to_graph
from pathengine.engine import PathEngine
from pathengine.model import CancelToken, Edge, QueryCancelled
from pathengine.snapshot import GraphClosedError, GraphSnapshot, SnapshotRegistry

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "sample_graph.json"


def _sample_engine(max_cached_sources: int = 16) -> PathEngine:
    spec = load_sample(SAMPLE)
    nodes, edges = sample_to_graph(spec)
    return PathEngine(nodes, edges, max_cached_sources=max_cached_sources)


def _sample_update_kwargs(spec, update: dict) -> dict:
    return {k: v for k, v in update.items() if k != "eid" and k != "scene"}


class TestMVCCSnapshotIsolation(unittest.TestCase):
    def test_old_session_reads_start_version_after_all_updates(self):
        spec = load_sample(SAMPLE)
        engine = _sample_engine()
        try:
            old = engine.begin_session(spec["source"])
            try:
                v0 = old.path(spec["target"])
                self.assertEqual(v0.version, 0)
                self.assertEqual(v0.cost, 5)
                self.assertEqual(v0.edges, ("e01", "e02"))

                # 启动版本 v0 的租约必须把旧图钉住。
                self.assertTrue(engine.registry.is_alive(0))
                self.assertEqual(engine.registry.refcount(0), 2)  # 会话 + 缓存表

                for upd in spec["updates"]:
                    report = engine.update_edge(upd["eid"], **_sample_update_kwargs(spec, upd))
                    self.assertTrue(report.changed)

                self.assertEqual(engine.current_version(), 7)

                # 旧会话的所有查询仍读 v0：代价 5、规范路径 e01-e02，
                # 且结果经过启动快照的边存在性/衔接/费用一致性校验。
                stale = old.path(spec["target"])
                self.assertEqual(stale.version, 0)
                self.assertEqual(stale.cost, 5)
                self.assertEqual(stale.edges, ("e01", "e02"))
                self.assertEqual(stale.nodes, ("S", "A", "T"))
            finally:
                old.close()

            # 会话租约释放后，v0 引用归零即被回收（缓存早已推进到 v7）。
            self.assertFalse(engine.registry.is_alive(0))
            self.assertTrue(engine.registry.get(0) is None)

            # 新查询读当前 v7：最终脚本把 e10 降到 1，S->T = 2 走 e05-e10。
            fresh = engine.query(spec["source"], spec["target"])
            self.assertEqual(fresh.version, 7)
            self.assertEqual(fresh.cost, 2)
            self.assertEqual(fresh.edges, ("e05", "e10"))

            # 写线程在每次更新时推进了缓存源 S，新查询应命中 v7 缓存。
            stats = engine.cache.stats()
            self.assertGreaterEqual(stats["hits"], 1)
            self.assertEqual(stats["versions"]["S"], 7)
        finally:
            engine.close()

    def test_concurrent_old_and_new_sessions_see_different_versions(self):
        engine = _sample_engine()
        try:
            old = engine.begin_session("S")
            engine.update_edge("e02", weight=4)  # v1：T 改走 e03-e04，代价 5
            new = engine.query("S", "T")
            self.assertEqual(new.version, 1)
            self.assertEqual(new.cost, 5)
            self.assertEqual(new.edges, ("e03", "e04"))
            # 旧会话不受影响。
            self.assertEqual(old.path("T").edges, ("e01", "e02"))
            old.close()
        finally:
            engine.close()

    def test_noop_update_does_not_advance_version(self):
        engine = _sample_engine()
        try:
            before = engine.current_version()
            report = engine.update_edge("e01", weight=2, active=True)
            self.assertFalse(report.changed)
            self.assertEqual(report.version, before)
            self.assertEqual(engine.current_version(), before)
        finally:
            engine.close()


class TestCacheLRUAndCancel(unittest.TestCase):
    def test_repeated_query_hits_cache(self):
        engine = _sample_engine()
        try:
            r1 = engine.query("S", "T")
            misses_after_first = engine.cache.stats()["misses"]
            r2 = engine.query("S", "T")
            stats = engine.cache.stats()
            self.assertGreaterEqual(stats["hits"], 1)
            self.assertEqual(r1.edges, r2.edges)
            self.assertEqual(r1.cost, r2.cost)
        finally:
            engine.close()

    def test_lru_eviction_releases_and_recomputes(self):
        engine = _sample_engine(max_cached_sources=2)
        try:
            engine.query("S", "T")   # 缓存 S
            engine.query("A", "T")   # 缓存 A
            engine.query("B", "T")   # 容量 2 -> LRU 淘汰 S
            stats = engine.cache.stats()
            self.assertGreaterEqual(stats["evictions"], 1)
            self.assertEqual(stats["size"], 2)
            self.assertEqual(engine.cache.sources(), ["A", "B"])

            # 被淘汰的 S 再次查询：缓存 miss 后重算，结果仍正确。
            before_misses = stats["misses"]
            result = engine.query("S", "T")
            self.assertEqual(result.cost, 5)
            self.assertEqual(result.edges, ("e01", "e02"))
            self.assertGreaterEqual(engine.cache.stats()["misses"], before_misses + 1)
            # S 重新入缓存后，LRU 最久未用的 A 被淘汰。
            self.assertEqual(engine.cache.sources(), ["B", "S"])
        finally:
            engine.close()

    def test_precancelled_token_raises(self):
        engine = _sample_engine()
        try:
            token = CancelToken()
            token.cancel()
            with self.assertRaises(QueryCancelled):
                engine.query("S", "T", token=token)
            # 取消不影响引擎与后续查询。
            self.assertEqual(engine.query("S", "T").cost, 5)
        finally:
            engine.close()

    def test_cancel_mid_computation_releases_session_lease(self):
        from pathengine.benchmark import grid_graph

        nodes, edges, _ = grid_graph(rows=40, cols=40, update_count=8)
        engine = PathEngine(nodes, edges, max_cached_sources=4)
        token = CancelToken()
        events = {"entered": False}

        def hook(_node, _dist):
            if not events["entered"]:
                events["entered"] = True
                token.cancel()

        try:
            with engine.begin_session(0, token=token) as session:
                with self.assertRaises(QueryCancelled):
                    session.path(39 * 40 + 39, use_cache=False, on_settle=hook)
                # 会话仍可显式关闭；with 退出时再次 release 必须幂等。
            self.assertTrue(events["entered"])
            # 租约已随上下文释放；v0 是当前版本，引擎仍可查询。
            self.assertEqual(engine.current_version(), 0)
            result = engine.query(0, 39 * 40 + 39)
            self.assertTrue(result.reachable)
        finally:
            engine.close()


class TestSnapshotRegistryLifetime(unittest.TestCase):
    def _snap(self, version=0):
        nodes = ("S", "T")
        edges = [Edge("e1", "S", "T", 1)]
        return GraphSnapshot(version, nodes, edges)

    def test_pin_release_reclaims_when_refcount_zero(self):
        reg = SnapshotRegistry()
        snap = self._snap(0)
        reg.register(snap)
        lease = reg.pin_snapshot(snap)
        self.assertEqual(reg.refcount(0), 1)
        lease.release()
        self.assertFalse(reg.is_alive(0))
        self.assertTrue(snap.closed)
        self.assertIn(0, reg.reclaimed_versions())
        with self.assertRaises(GraphClosedError):
            snap.outgoing("S")

    def test_release_twice_is_idempotent(self):
        reg = SnapshotRegistry()
        snap = self._snap(0)
        reg.register(snap)
        lease = reg.pin_snapshot(snap)
        lease.release()
        lease.release()  # 不应再次扣减 / 报错
        self.assertEqual(reg.refcount(0), 0)
        self.assertFalse(reg.is_alive(0))

    def test_current_version_protected_from_reclaim(self):
        reg = SnapshotRegistry()
        snap0 = self._snap(0)
        reg.register(snap0)
        reg.set_current(0)
        lease = reg.pin_snapshot(snap0)
        lease.release()
        # 引用归零但仍是当前版本：保留。
        self.assertTrue(reg.is_alive(0))
        self.assertFalse(snap0.closed)
        # 当前指针移到 v1 后，maybe_reclaim 立即回收 v0。
        snap1 = self._snap(1)
        reg.register(snap1)
        reg.set_current(1)
        self.assertTrue(reg.maybe_reclaim(0))
        self.assertFalse(reg.is_alive(0))
        self.assertTrue(snap0.closed)
        self.assertTrue(reg.is_alive(1))

    def test_pin_recycled_version_raises(self):
        reg = SnapshotRegistry()
        snap = self._snap(0)
        reg.register(snap)
        lease = reg.pin_snapshot(snap)
        lease.release()
        with self.assertRaises(GraphClosedError):
            reg.pin(0)

    def test_duplicate_registration_rejected(self):
        reg = SnapshotRegistry()
        snap = self._snap(0)
        reg.register(snap)
        with self.assertRaises(Exception):
            reg.register(self._snap(0))


if __name__ == "__main__":
    unittest.main()
