"""测试共用的随机图 / 随机更新生成器（仅测试使用）。"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Sequence, Tuple

from pathengine.model import Edge


def random_graph(
    rng: random.Random,
    n: int = 10,
    *,
    edge_prob: float = 0.35,
    weight_lo: int = 1,
    weight_hi: int = 5,
) -> Tuple[List[int], List[Edge]]:
    """生成随机有向图（节点为 int，边 ID 为 e1..）。"""
    nodes = list(range(n))
    edges: List[Edge] = []
    eid = 0
    for u in range(n):
        for v in range(n):
            if u == v:
                continue
            if rng.random() < edge_prob:
                eid += 1
                edges.append(
                    Edge(f"e{eid}", u, v, rng.randint(weight_lo, weight_hi), active=True)
                )
    return nodes, edges


def random_update(rng: random.Random, edges: Sequence[Edge]) -> Dict[str, Any]:
    """生成一条合法的随机更新（权值升降 / 可用性切换）。"""
    edge = rng.choice(edges)
    kind = rng.randrange(4)
    if kind == 0:  # 随机新权值（可能与旧值相同 -> no-op）
        return {"eid": edge.eid, "weight": rng.randint(0, 8)}
    if kind == 1:  # 明显上升
        return {"eid": edge.eid, "weight": edge.weight + rng.randint(1, 6)}
    if kind == 2:  # 切换可用性
        return {"eid": edge.eid, "active": not edge.active}
    # 恢复可用并给随机权值
    return {"eid": edge.eid, "active": True, "weight": rng.randint(1, 6)}
