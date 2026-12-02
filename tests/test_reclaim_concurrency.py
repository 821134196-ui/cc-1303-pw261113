"""缓存淘汰 × 查询取消并发的回收安全性测试（真实线程 + 确定性屏障竞态）。"""
import unittest

from pathengine.stress import deterministic_evict_cancel_race, threaded_stress


class TestEvictCancelRace(unittest.TestCase):
    def test_deterministic_barrier_race_20_iterations(self):
        result = deterministic_evict_cancel_race(iterations=20)
        self.assertEqual(result["races"], 20)
        self.assertTrue(
            result["ok"],
            msg="竞态中出现错误: " + "; ".join(result["errors"][:5]),
        )
        # 每个迭代都应观察到 v1 被回收。
        self.assertIn(1, result["reclaimed_versions"])

    def test_light_threaded_stress_seed_1303(self):
        stats = threaded_stress(
            rows=16, cols=16, writers=1, readers=4,
            updates_per_writer=12, queries_per_reader=8,
            cache_size=3, seed=1303,
        )
        self.assertTrue(
            stats["ok"],
            msg="压力测试出现异常: " + "; ".join(stats["errors"][:5]),
        )
        self.assertGreater(stats["successes"], 0)
        self.assertGreaterEqual(stats["reclaimed_count"], stats["current_version"])
        self.assertEqual(stats["alive_versions"], (stats["current_version"],))

    def test_threaded_stress_multiple_seeds(self):
        for seed in (1304, 1305, 1306):
            with self.subTest(seed=seed):
                stats = threaded_stress(
                    rows=12, cols=12, writers=1, readers=3,
                    updates_per_writer=10, queries_per_reader=6,
                    cache_size=3, seed=seed,
                )
                self.assertTrue(
                    stats["ok"],
                    msg=f"seed {seed} 异常: " + "; ".join(stats["errors"][:5]),
                )
                self.assertEqual(stats["alive_versions"], (stats["current_version"],))
                self.assertGreaterEqual(stats["reclaimed_count"], stats["current_version"])


if __name__ == "__main__":
    unittest.main()
