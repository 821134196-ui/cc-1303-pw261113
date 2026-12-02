"""暴力枚举 oracle：在小图上列出全部简单路径，作为正确性黄金参照。

非负权图中最短路必可去掉环变成简单路径，因此枚举全部简单路径并按
``(cost, edge-id 序列)`` 排序，其首个结果就是引擎采用的规范路径。
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from .snapshot import GraphSnapshot


def enumerate_simple_paths(
    snap: GraphSnapshot, source: Any, target: Any, *, limit: Optional[int] = None
) -> List[Tuple[int, Tuple[Any, ...], Tuple[Any, ...]]]:
    """返回 ``[(cost, edge_ids, node_ids), ...]``，按规范键升序。"""
    results: List[Tuple[int, Tuple[Any, ...], Tuple[Any, ...]]] = []

    def dfs(u: Any, seen: set, cost: int, edges: list, nodes: list) -> None:
        if u == target:
            results.append((cost, tuple(edges), tuple(nodes)))
            return
        for eid, v, w in snap.outgoing(u):
            if v in seen:
                continue
            seen.add(v)
            edges.append(eid)
            nodes.append(v)
            dfs(v, seen, cost + w, edges, nodes)
            nodes.pop()
            edges.pop()
            seen.discard(v)
            if limit is not None and len(results) >= limit:
                return

    dfs(source, {source}, 0, [], [source])
    results.sort(key=lambda r: (r[0], r[1]))
    return results


def canonical_oracle(snap: GraphSnapshot, source: Any, target: Any):
    paths = enumerate_simple_paths(snap, source, target)
    return paths[0] if paths else None


def equal_cost_shortest_paths(
    snap: GraphSnapshot, source: Any, target: Any
) -> List[Tuple[int, Tuple[Any, ...], Tuple[Any, ...]]]:
    """返回所有与最优费用相等的简单路径（即“等长/等权路径”集合）。"""
    paths = enumerate_simple_paths(snap, source, target)
    if not paths:
        return []
    best_cost = paths[0][0]
    return [p for p in paths if p[0] == best_cost]
