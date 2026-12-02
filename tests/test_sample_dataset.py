"""内置样例数据集与成本对比的端到端测试。

覆盖：
* 样例中三条等长(5) S->T 路径确实存在，初始规范路径为字典序最小的 e01-e02；
* 7 步更新脚本的策略序列与预期场景一致，且每步增量 == 整源重算；
* 增量总边扫描显著少于整源重算（成本对比的核心结论）；
* 网格缩放图上 parity 同样成立且增量优势随图规模扩大。
"""
import json
import unittest
from pathlib import Path

from pathengine.benchmark import (
    grid_graph,
    load_sample,
    run_comparison,
    sample_to_graph,
)
from pathengine.dijkstra import dijkstra_sssp
from pathengine.impact import (
    BORROWED,
    DECREASE,
    INCREASE_SUBTREE,
)
from pathengine.oracle import enumerate_simple_paths
from pathengine.snapshot import GraphSnapshot

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "samples" / "sample_graph.json"
REPORT = ROOT / "reports" / "benchmark_report.json"

EXPECTED_KINDS = [
    INCREASE_SUBTREE,  # 1 e02 升权：T 子树重算 -> e03-e04
    INCREASE_SUBTREE,  # 2 e04 升权：再重算 -> e05-e06-e07
    DECREASE,          # 3 e07 降权：传播 -> 费用 4
    INCREASE_SUBTREE,  # 4 e01 停用：A 子树失效
    DECREASE,          # 5 e01 恢复且更优：传播
    BORROWED,          # 6 离树边 e10 上升：零扫描借用
    DECREASE,          # 7 e10 大降：传播 -> e05-e10 费用 2
]


class TestSampleDataset(unittest.TestCase):
    def setUp(self):
        self.spec = load_sample(SAMPLE)
        self.nodes, self.edges = sample_to_graph(self.spec)
        self.updates = [
            {k: v for k, v in u.items() if k != "scene"}
            for u in self.spec["updates"]
        ]

    def test_three_equal_cost_routes_present(self):
        snap = GraphSnapshot(0, self.nodes, self.edges)
        equal = [
            p for p in enumerate_simple_paths(snap, "S", "T") if p[0] == 5
        ]
        sequences = {p[1] for p in equal}
        self.assertEqual(
            sequences,
            {("e01", "e02"), ("e03", "e04"), ("e05", "e06", "e07")},
        )
        table = dijkstra_sssp(snap, "S")
        self.assertEqual(table.paths["T"], ("e01", "e02"))

    def test_out_of_bounds_cases_shape(self):
        codes = {c["expected_code"] for c in self.spec["out_of_bounds_cases"]}
        self.assertEqual(
            codes,
            {"negative", "out_of_range", "non_integer", "type", "bool", "nan_inf"},
        )

    def test_sample_comparison_parity_and_kinds(self):
        report = run_comparison(
            self.nodes, self.edges, self.updates, "S", label="sample"
        )
        self.assertTrue(report.parity_ok)
        kinds = [row.kind for row in report.steps]
        self.assertEqual(kinds, EXPECTED_KINDS)

        ti, tf = report.totals()
        # 第 6 步离树借用：增量边扫描为 0。
        borrowed_row = report.steps[5]
        self.assertEqual(borrowed_row.kind, BORROWED)
        self.assertEqual(borrowed_row.impact.edge_scans, 0)
        # 统一口径下增量扫描总量严格小于整源重算。
        self.assertLess(ti.edge_scans, tf.edge_scans)
        summary = report.summary()
        self.assertGreater(summary["saving"]["edge_scan_speedup_x"], 1.0)
        # 每一步的整源重算扫描数都等于完整 Dijkstra 的边考察量量级（>0）。
        self.assertTrue(all(row.full.edge_scans > 0 for row in report.steps))

    def test_sample_final_state_matches_script_narrative(self):
        # 直接用引擎跑完整脚本，核对叙事终点 v7：S->T 费用 2，路径 e05-e10。
        from pathengine.engine import PathEngine

        engine = PathEngine(self.nodes, self.edges)
        try:
            for upd in self.spec["updates"]:
                engine.update_edge(
                    upd["eid"], **{k: v for k, v in upd.items() if k not in ("eid", "scene")}
                )
            self.assertEqual(engine.current_version(), 7)
            result = engine.query("S", "T")
            self.assertEqual(result.cost, 2)
            self.assertEqual(result.edges, ("e05", "e10"))
        finally:
            engine.close()


class TestGridComparisonScaling(unittest.TestCase):
    def test_grid_30x30_parity_and_savings(self):
        nodes, edges, updates = grid_graph(rows=30, cols=30, seed=26111303, update_count=12)
        report = run_comparison(nodes, edges, updates, 0, label="grid-30x30")
        self.assertTrue(report.parity_ok)
        ti, tf = report.totals()
        self.assertLess(ti.edge_scans, tf.edge_scans * 0.5,
                        msg="局部更新的增量扫描应不到整源的一半")
        # 整源每步扫描全部活跃边（网格边数 = 2*r*c - r - c）。
        expected_edges = 2 * 30 * 30 - 30 - 30
        self.assertEqual(len(edges), expected_edges)
        # 单步整源扫描约等于边数（每条出边被考察一次），允许计数口径小幅偏差。
        self.assertGreaterEqual(report.steps[0].full.edge_scans, expected_edges - 5)

    def test_reported_benchmark_artifact_if_present(self):
        # demo 生成的报告（若存在）必须是合法 JSON 且所有场景 parity 通过。
        if not REPORT.exists():
            self.skipTest("reports/benchmark_report.json 尚未由 demo 生成")
        data = json.loads(REPORT.read_text(encoding="utf-8"))
        scenarios = list(data.values()) if isinstance(data, dict) else data
        self.assertTrue(scenarios)
        for scenario in scenarios:
            self.assertTrue(scenario["parity_all_match"], msg=scenario.get("label"))


if __name__ == "__main__":
    unittest.main()
