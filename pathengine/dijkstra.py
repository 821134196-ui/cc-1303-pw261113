"""整源最短路径（基线策略）。

使用优先队列标签 ``(总权值, 边 ID 序列, 节点)``。由于边权非负，且路径键
按 ``(cost, edge-id tuple)`` 全序比较，弹出的首个非陈旧标签就是该节点的
规范（等代价时边 ID 字典序最小）最短路径。

该实现同时被三处使用：

* 新查询在缓存未命中 / 旧版本快照上的点到点计算；
* 增量策略的正确性对照（benchmark / 测试逐版本 parity）；
* 成本对比中的“整源重算”基线，计数口径与增量策略完全一致。
"""

from __future__ import annotations

import heapq
import time
from typing import Callable, Optional

from .model import CancelToken, NodeId
from .snapshot import GraphSnapshot
from .table import CostCounters, SourceTable, build_tree_children


def dijkstra_sssp(
    snapshot: GraphSnapshot,
    source: NodeId,
    *,
    token: Optional[CancelToken] = None,
    on_settle: Optional[Callable[[NodeId, int], None]] = None,
    counters: Optional[CostCounters] = None,
) -> SourceTable:
    """在给定快照上计算源点 ``source`` 的完整规范 SSSP。

    :param token: 协作取消令牌；在每个节点定稿前检查。
    :param on_settle: 可选回调 ``(node, dist)``，测试可用它制造确定性阻塞点。
    :param counters: 传入则累计工作计数；内部计时写入 ``elapsed_ns``。
    """
    c = counters or CostCounters()
    start = time.perf_counter_ns()

    if not snapshot.has_node(source):
        raise KeyError(f"源节点 {source!r} 不在图 v{snapshot.version} 中")

    dist: dict[NodeId, int] = {source: 0}
    paths: dict[NodeId, tuple] = {source: ()}
    pred_edge: dict[NodeId, object] = {}

    # 队列元素：(cost, 规范路径键, 节点)
    pq: list[tuple[int, tuple, NodeId]] = [(0, (), source)]

    while pq:
        if token is not None:
            token.raise_if_cancelled()
        d, path_key, u = heapq.heappop(pq)
        # 陈旧条目：已有更优（或同价但字典序更小）标签。
        if dist.get(u) != d or paths.get(u) != path_key:
            continue

        c.settled += 1
        if on_settle is not None:
            on_settle(u, d)
            if token is not None:
                token.raise_if_cancelled()

        for eid, v, w in snapshot.outgoing(u):
            c.edge_scans += 1
            c.relax_attempts += 1
            nd = d + w
            new_key = path_key + (eid,)
            old_d = dist.get(v)
            if old_d is None or (nd, new_key) < (old_d, paths[v]):
                c.relax_updates += 1
                dist[v] = nd
                paths[v] = new_key
                pred_edge[v] = eid
                heapq.heappush(pq, (nd, new_key, v))

    c.elapsed_ns += time.perf_counter_ns() - start

    children = build_tree_children(pred_edge, snapshot.edge_tail_map())  # type: ignore[arg-type]
    return SourceTable(
        source=source,
        version=snapshot.version,
        dist=dist,
        paths=paths,
        pred_edge=pred_edge,  # type: ignore[arg-type]
        tree_children=children,
    )
