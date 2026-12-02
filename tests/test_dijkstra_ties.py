"""Dijkstra 确定性决胜：等长路径按边 ID 字典序，且与暴力 oracle 一致。"""
import random
import unittest

from pathengine.benchmark import load_sample
from pathengine.dijkstra import dijkstra_sssp
from pathengine.model import Edge
from pathengine.oracle import enumerate_simple_paths
from pathengine.snapshot import GraphSnapshot

from tests.factory import random_graph

SAMPLE = "/workspace/samples/sample_graph.json"


def _sample_snapshot():
    spec = load_sample(SAMPLE)
    edges = [Edge(e["eid"], e["u"], e["v"], e["weight"], True) for e in spec["edges"]]
    return GraphSnapshot(0, tuple(spec["nodes"]), edges), spec


class TestEqualCostTieBreaking(unittest.TestCase):
    def test_sample_three_equal_routes_initial(self):
        snap, spec = _sample_snapshot()
        table = dijkstra_sssp(snap, spec["source"])
        # 初始三条路线代价均为 5；规范选择边 ID 字典序最小的 e01,e02。
        self.assertEqual(table.dist[spec["target"]], 5)
        self.assertEqual(table.paths[spec["target"]], ("e01", "e02"))
        # oracle 列出全部等长路径。
        equal = [
            p for p in enumerate_simple_paths(snap, "S", "T") if p[0] == 5
        ]
        edge_seqs = [p[1] for p in equal]
        self.assertIn(("e01", "e02"), edge_seqs)
        self.assertIn(("e03", "e04"), edge_seqs)
        self.assertIn(("e05", "e06", "e07"), edge_seqs)
        # 决胜规则必须选择排序后的第一条。
        canonical = min(equal, key=lambda p: p[1])
        self.assertEqual(table.paths["T"], canonical[1])

    def test_diamond_tie_picks_lexicographically_smallest(self):
        # 两条严格等长的两跳菱形路径：e1/e4 与 e2/e3 代价相同。
        nodes = ("S", "A", "B", "T")
        edges = [
            Edge("e1", "S", "A", 1),
            Edge("e2", "S", "B", 1),
            Edge("e3", "B", "T", 2),
            Edge("e4", "A", "T", 2),
        ]
        snap = GraphSnapshot(1, nodes, edges)
        table = dijkstra_sssp(snap, "S")
        self.assertEqual(table.dist["T"], 3)
        self.assertEqual(table.paths["T"], ("e1", "e4"))

    def test_tie_break_independent_of_insertion_order(self):
        nodes = ("S", "A", "B", "T")
        base = [
            Edge("e1", "S", "A", 1),
            Edge("e2", "S", "B", 1),
            Edge("e3", "B", "T", 2),
            Edge("e4", "A", "T", 2),
        ]
        t1 = dijkstra_sssp(GraphSnapshot(1, nodes, base), "S")
        t2 = dijkstra_sssp(GraphSnapshot(2, nodes, list(reversed(base))), "S")
        self.assertEqual(dict(t1.dist), dict(t2.dist))
        self.assertEqual(dict(t1.paths), dict(t2.paths))
        self.assertEqual(t1.paths["T"], ("e1", "e4"))

    def test_zero_weight_edges_supported(self):
        nodes = ("S", "A", "T")
        edges = [Edge("e1", "S", "A", 0), Edge("e2", "A", "T", 0)]
        snap = GraphSnapshot(1, nodes, edges)
        table = dijkstra_sssp(snap, "S")
        self.assertEqual(table.dist["T"], 0)
        self.assertEqual(table.paths["T"], ("e1", "e2"))


class TestDijkstraAgainstOracle(unittest.TestCase):
    def test_random_small_graphs_match_brute_force(self):
        rng = random.Random(20261203)
        for trial in range(120):
            n = rng.randint(3, 8)
            nodes, edges = random_graph(rng, n=n, edge_prob=0.4, weight_lo=0, weight_hi=4)
            snap = GraphSnapshot(trial, nodes, edges)
            source = nodes[rng.randrange(n)]
            table = dijkstra_sssp(snap, source)
            for target in nodes:
                if target == source:
                    continue
                paths = enumerate_simple_paths(snap, source, target, limit=2000)
                if not paths:
                    self.assertNotIn(target, table.dist, msg=f"trial {trial} {source}->{target}")
                    self.assertNotIn(target, table.paths)
                    continue
                best_cost, best_edges, _ = min(paths, key=lambda p: (p[0], p[1]))
                self.assertIn(target, table.dist, msg=f"trial {trial}")
                self.assertEqual(table.dist[target], best_cost, msg=f"trial {trial} {source}->{target}")
                self.assertEqual(
                    table.paths[target], best_edges,
                    msg=f"tie mismatch trial {trial} {source}->{target}: "
                        f"{table.paths[target]} vs {best_edges}",
                )

    def test_unreachable_target(self):
        nodes = ("S", "A", "T")
        edges = [Edge("e1", "S", "A", 1)]
        snap = GraphSnapshot(1, nodes, edges)
        table = dijkstra_sssp(snap, "S")
        self.assertEqual(table.dist, {"S": 0, "A": 1})
        self.assertNotIn("T", table.dist)

    def test_cancellation_stops_and_raises(self):
        from pathengine.model import CancelToken, QueryCancelled

        nodes, edges = random_graph(random.Random(7), n=30, edge_prob=0.5, weight_hi=3)
        snap = GraphSnapshot(1, nodes, edges)
        token = CancelToken()
        token.cancel()
        with self.assertRaises(QueryCancelled):
            dijkstra_sssp(snap, nodes[0], token=token)

        token2 = CancelToken()

        def cancel_on_settle(_node, _d):
            token2.cancel()

        with self.assertRaises(QueryCancelled):
            dijkstra_sssp(snap, nodes[0], token=token2, on_settle=cancel_on_settle)


if __name__ == "__main__":
    unittest.main()
