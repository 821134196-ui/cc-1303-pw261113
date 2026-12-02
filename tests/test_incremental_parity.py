"""增量影响追踪 vs 整源重算：随机更新序列上的逐表 parity。"""
import random
import unittest

from pathengine.benchmark import apply_update
from pathengine.dijkstra import dijkstra_sssp
from pathengine.impact import (
    BORROWED,
    DECREASE,
    INCREASE_SUBTREE,
    advance_source_table,
)
from pathengine.model import Edge
from pathengine.snapshot import GraphSnapshot
from pathengine.table import tables_equal

from tests.factory import random_graph, random_update


def run_sequence(nodes, edges, updates, source, *, start_version=0):
    """逐条应用更新，每步比较增量表与全新 Dijkstra。

    返回 (snap, kinds, scan_total)。任何一步不一致立即 AssertionError。
    """
    snap = GraphSnapshot(start_version, nodes, edges)
    table = dijkstra_sssp(snap, source)
    kinds = []
    scan_total = 0
    for i, update in enumerate(updates):
        new_snap = apply_update(snap, update)
        outcome = advance_source_table(table, snap, new_snap, update["eid"])
        fresh = dijkstra_sssp(new_snap, source)
        if not tables_equal(outcome.table, fresh):
            diffs = []
            for node in fresh.dist:
                if outcome.table.dist.get(node) != fresh.dist.get(node):
                    diffs.append(
                        f"node={node} inc={outcome.table.dist.get(node)} "
                        f"full={fresh.dist.get(node)}"
                    )
            for node in outcome.table.dist:
                if node not in fresh.dist:
                    diffs.append(f"node={node} inc={outcome.table.dist[node]} full=MISSING")
            raise AssertionError(
                f"parity failed step {i} update={update} kind={outcome.kind}\n"
                + "\n".join(diffs[:10])
            )
        kinds.append(outcome.kind)
        scan_total += outcome.edge_scans
        table = outcome.table
        snap = new_snap
    return snap, kinds, scan_total


class TestIncrementalParityRandom(unittest.TestCase):
    def test_many_random_sequences_single_source(self):
        rng = random.Random(424242)
        kind_seen = {BORROWED: 0, DECREASE: 0, INCREASE_SUBTREE: 0}
        for trial in range(60):
            n = rng.randint(4, 12)
            nodes, edges = random_graph(
                rng, n=n, edge_prob=rng.uniform(0.25, 0.55),
                weight_lo=0, weight_hi=6,
            )
            if not edges:
                continue
            source = nodes[rng.randrange(n)]
            updates = [random_update(rng, edges) for _ in range(rng.randint(1, 14))]
            _, kinds, _ = run_sequence(nodes, edges, updates, source, start_version=trial)
            for k in kinds:
                self.assertIn(k, kind_seen)
                kind_seen[k] += 1
        # 三种策略都必须在随机序列中真实出现过，否则覆盖有缺口。
        self.assertGreater(kind_seen[BORROWED], 0)
        self.assertGreater(kind_seen[DECREASE], 0)
        self.assertGreater(kind_seen[INCREASE_SUBTREE], 0,
                           "随机序列应能触发增权/停用子树重算分支")

    def test_tie_rich_graph_parity_under_updates(self):
        # 大量等长边，强化字典序决胜在增量分支中的正确性。
        rng = random.Random(99)
        for trial in range(30):
            n = rng.randint(5, 10)
            nodes = list(range(n))
            edges = []
            eid = 0
            for u in range(n):
                for v in range(u + 1, n):
                    if rng.random() < 0.5:
                        eid += 1
                        edges.append(
                            Edge(f"e{eid}", u, v, rng.choice([1, 2, 2, 3]), True)
                        )
            if not edges:
                continue
            updates = [random_update(rng, edges) for _ in range(10)]
            run_sequence(nodes, edges, updates, 0, start_version=100 + trial)

class TestBorrowedBehavior(unittest.TestCase):
    def test_off_tree_increase_is_borrowed_with_zero_scans(self):
        # 规范树 S->T 走 e1,e2（代价 2）；e4 是另一条等? 不，是代价 200 的
        # 离树边（pred[T]=e2）。上调离树边不可能影响任何规范路径。
        nodes = ("S", "A", "B", "T")
        edges = [
            Edge("e1", "S", "A", 1),
            Edge("e2", "A", "T", 1),
            Edge("e3", "S", "B", 100),
            Edge("e4", "B", "T", 100),
        ]
        snap0 = GraphSnapshot(0, nodes, edges)
        table0 = dijkstra_sssp(snap0, "S")
        self.assertEqual(table0.paths["T"], ("e1", "e2"))
        self.assertEqual(table0.pred_edge["T"], "e2")
        snap1 = apply_update(snap0, {"eid": "e4", "weight": 200})
        outcome = advance_source_table(table0, snap0, snap1, "e4")
        self.assertEqual(outcome.kind, BORROWED)
        self.assertEqual(outcome.edge_scans, 0)
        self.assertTrue(tables_equal(outcome.table, table0))
        self.assertEqual(outcome.table.version, 1)

    def test_off_tree_decrease_that_cannot_win_borrows(self):
        # e4 从 100 降到 50：经 e4 到 T 的候选代价 100+50=150，仍远劣于 2；
        # 下降传播考察变化边后无任何标签改进，结果按 borrowed 复用。
        nodes = ("S", "A", "B", "T")
        edges = [
            Edge("e1", "S", "A", 1),
            Edge("e2", "A", "T", 1),
            Edge("e3", "S", "B", 100),
            Edge("e4", "B", "T", 100),
        ]
        snap0 = GraphSnapshot(0, nodes, edges)
        table0 = dijkstra_sssp(snap0, "S")
        snap1 = apply_update(snap0, {"eid": "e4", "weight": 50})
        outcome = advance_source_table(table0, snap0, snap1, "e4")
        self.assertEqual(outcome.kind, BORROWED)
        self.assertEqual(outcome.table.paths["T"], ("e1", "e2"))

    def test_noop_equal_weight_borrowed(self):
        nodes = ("S", "T")
        edges = [Edge("e1", "S", "T", 3)]
        snap0 = GraphSnapshot(0, nodes, edges)
        table0 = dijkstra_sssp(snap0, "S")
        snap1 = apply_update(snap0, {"eid": "e1", "weight": 3})
        outcome = advance_source_table(table0, snap0, snap1, "e1")
        self.assertEqual(outcome.kind, BORROWED)
        self.assertEqual(outcome.edge_scans, 0)

    def test_tree_edge_roundtrip_switching_winner(self):
        # 主路线 e1-e2（代价 2）与备选 e3-e4（代价 4）。按
        # “升树边 -> 子树重算切换到备选 -> 降回 -> 切回主路线 -> 停用 -> 恢复”
        # 的顺序更新同一条树边 e2，每步都必须与整源 Dijkstra 一致。
        nodes = ("S", "A", "B", "T")
        edges = [
            Edge("e1", "S", "A", 1),
            Edge("e2", "A", "T", 1),
            Edge("e3", "S", "B", 2),
            Edge("e4", "B", "T", 2),
        ]
        updates = [
            {"eid": "e2", "weight": 5},                    # 树边升权：T 改走 e3-e4 (4)
            {"eid": "e2", "weight": 0},                    # 降权：e1-e2 = 1 夺回
            {"eid": "e2", "active": False},                # 停用：回到 e3-e4 (4)
            {"eid": "e2", "active": True, "weight": 1},    # 恢复：e1-e2 = 2
        ]
        snap, kinds, _ = run_sequence(nodes, edges, updates, "S")
        table = dijkstra_sssp(snap, "S")
        self.assertEqual(table.paths["T"], ("e1", "e2"))
        self.assertEqual(table.dist["T"], 2)
        self.assertIn(INCREASE_SUBTREE, kinds)
        self.assertIn(DECREASE, kinds)
        self.assertEqual(kinds[0], INCREASE_SUBTREE)
        self.assertEqual(kinds[1], DECREASE)
        self.assertEqual(kinds[2], INCREASE_SUBTREE)
        self.assertEqual(kinds[3], DECREASE)


if __name__ == "__main__":
    unittest.main()
