"""按边追踪影响（pointwise impact tracking）的增量 SSSP 推进。

对一次单条边更新 ``e=(u,v)``（权值或可用状态变化），对每个已缓存源点的
旧距离表做**点式影响追踪**，分三种情形：

1. ``borrowed``（边变化但不在规范最短路树上）：
   该源点的所有规范最短路径都不经过 e，权值上调/删除只会让经过 e 的路径
   变差或消失，不可能产生更优路径；旧距离与规范路径全部继续有效，直接把
   整张表“借用”到新版本，工作量近似 O(1)。

2. ``decrease``（权值下降 / 边启用 / 新增）：
   以变化边在其头部 ``v`` 产生的新标签为种子，沿新图做受限 Dijkstra 传播，
   只有标签被改进的节点才入队、才扫描出边；未受影响节点的旧标签作为可行
   上界保留。

3. ``increase-subtree``（权值上升 / 边禁用 / 删除，且 e 在最短路树上）：
   e 是树边 ``pred[v]=e``，则旧规范路径使用 e 的节点恰好是 ``v`` 的最短路
   树子树 ``S``。清空 ``S`` 内标签，通过新图的反向邻接扫描所有
   “干净节点 → S” 的边界边作为种子，在 ``S`` 内做字典序 Dijkstra 重算；
   ``S`` 外节点的规范路径不经过 e，标签定稿不变。

三种情形都与 :func:`pathengine.dijkstra.dijkstra_sssp` 逐标签 parity
（测试中的随机序列与 benchmark 每步都会校验）。
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from .model import EdgeId, NodeId
from .snapshot import GraphSnapshot
from .table import (
    CostCounters,
    SourceTable,
    build_tree_children,
    subtree_nodes,
)

BORROWED = "borrowed"
DECREASE = "decrease-propagation"
INCREASE_SUBTREE = "increase-subtree"


@dataclass
class ImpactOutcome:
    eid: EdgeId
    kind: str
    table: SourceTable
    counters: CostCounters
    old_effective: Optional[int]
    new_effective: Optional[int]
    affected_nodes: Tuple[NodeId, ...] = ()

    @property
    def edge_scans(self) -> int:
        return self.counters.edge_scans


def _make_table(
    old: SourceTable,
    new_snap: GraphSnapshot,
    dist: dict,
    paths: dict,
    pred: dict,
) -> SourceTable:
    children = build_tree_children(pred, new_snap.edge_tail_map())
    return SourceTable(
        source=old.source,
        version=new_snap.version,
        dist=dist,
        paths=paths,
        pred_edge=pred,
        tree_children=children,
    )


def _borrow(old: SourceTable, new_snap: GraphSnapshot, c: CostCounters) -> SourceTable:
    # 复制映射，使新旧表各自拥有独立容器（表逻辑上不可变）。
    return _make_table(
        old,
        new_snap,
        dict(old.dist),
        dict(old.paths),
        dict(old.pred_edge),
    )


def advance_source_table(
    old: SourceTable,
    old_snap: GraphSnapshot,
    new_snap: GraphSnapshot,
    eid: EdgeId,
    counters: Optional[CostCounters] = None,
) -> ImpactOutcome:
    """把源点 ``old.source`` 的表从 ``old_snap`` 版本推进到 ``new_snap``。

    调用方保证 ``eid`` 是这两个版本之间唯一发生有效状态变化的边，且
    ``old.version == old_snap.version``、``old.table`` 是在 ``old_snap``
    上得到的规范表。
    """
    c = counters or CostCounters()
    start = time.perf_counter_ns()

    old_edge = old_snap.get_edge(eid)
    new_edge = new_snap.get_edge(eid)
    old_eff = old_edge.effective_weight
    new_eff = new_edge.effective_weight

    if old_eff == new_eff:
        # 有效状态没有变化（例如重复提交相同权值）：原样借用。
        c.borrowed = True
        table = _borrow(old, new_snap, c)
        c.elapsed_ns += time.perf_counter_ns() - start
        return ImpactOutcome(eid, BORROWED, table, c, old_eff, new_eff, (old.source,))

    decreasing = new_eff is not None and (old_eff is None or new_eff < old_eff)

    if decreasing:
        table, affected = _propagate_decrease(old, new_snap, eid, c)
        kind = DECREASE if c.relax_updates > 0 else BORROWED
        if kind == BORROWED:
            c.borrowed = True
        c.elapsed_ns += time.perf_counter_ns() - start
        return ImpactOutcome(eid, kind, table, c, old_eff, new_eff, affected)

    # ---- 权值上升 / 边禁用 / 删除 --------------------------------------
    head = new_edge.v
    tree_edge_here = old.pred_edge.get(head) == eid
    if not tree_edge_here:
        # 变化边不在该源点的规范最短路树上：所有规范路径不受影响。
        c.borrowed = True
        c.elapsed_ns += time.perf_counter_ns() - start
        table = _borrow(old, new_snap, c)
        return ImpactOutcome(eid, BORROWED, table, c, old_eff, new_eff, ())

    table, affected = _recompute_increase_subtree(old, new_snap, eid, c)
    c.elapsed_ns += time.perf_counter_ns() - start
    return ImpactOutcome(eid, INCREASE_SUBTREE, table, c, old_eff, new_eff, affected)


# ---------------------------------------------------------------------------
# 下降传播
# ---------------------------------------------------------------------------

def _propagate_decrease(
    old: SourceTable,
    new_snap: GraphSnapshot,
    eid: EdgeId,
    c: CostCounters,
) -> Tuple[SourceTable, Tuple[NodeId, ...]]:
    dist = dict(old.dist)
    paths = dict(old.paths)
    pred = dict(old.pred_edge)

    edge = new_snap.get_edge(eid)
    u, v = edge.u, edge.v
    pq: list[tuple[int, tuple, NodeId]] = []
    affected: list[NodeId] = []

    du = dist.get(u)
    new_eff = edge.effective_weight
    if du is not None and new_eff is not None:
        # 考察变化边本身（计入一次边扫描 / 松弛尝试）。
        c.edge_scans += 1
        c.relax_attempts += 1
        cand_d = du + new_eff
        cand_p = paths[u] + (eid,)
        old_d = dist.get(v)
        if old_d is None or (cand_d, cand_p) < (old_d, paths[v]):
            c.relax_updates += 1
            c.seeds += 1
            dist[v] = cand_d
            paths[v] = cand_p
            pred[v] = eid
            heapq.heappush(pq, (cand_d, cand_p, v))
            affected.append(v)

    while pq:
        d, path_key, x = heapq.heappop(pq)
        if dist.get(x) != d or paths.get(x) != path_key:
            continue
        c.settled += 1
        if x not in affected:
            affected.append(x)

        for eid2, y, w in new_snap.outgoing(x):
            c.edge_scans += 1
            c.relax_attempts += 1
            nd = d + w
            new_key = path_key + (eid2,)
            old_d = dist.get(y)
            if old_d is None or (nd, new_key) < (old_d, paths[y]):
                c.relax_updates += 1
                dist[y] = nd
                paths[y] = new_key
                pred[y] = eid2
                heapq.heappush(pq, (nd, new_key, y))

    table = _make_table(old, new_snap, dist, paths, pred)
    return table, tuple(affected)


# ---------------------------------------------------------------------------
# 上升 / 删除：最短路树子树局部重算
# ---------------------------------------------------------------------------

def _recompute_increase_subtree(
    old: SourceTable,
    new_snap: GraphSnapshot,
    eid: EdgeId,
    c: CostCounters,
) -> Tuple[SourceTable, Tuple[NodeId, ...]]:
    edge = new_snap.get_edge(eid)
    root = edge.v

    # 旧规范树上，所有经过 e 的路径终点都在 root 的子树内。
    subtree = subtree_nodes(root, old.tree_children)
    c.subtree_size = len(subtree)
    affected = tuple(sorted(subtree, key=str))

    # 干净节点（子树外）保留旧的定稿标签；脏节点标签清空后重算。
    dist = {n: d for n, d in old.dist.items() if n not in subtree}
    paths = {n: p for n, p in old.paths.items() if n not in subtree}
    pred = {n: pe for n, pe in old.pred_edge.items() if n not in subtree}

    pq: list[tuple[int, tuple, NodeId]] = []

    def offer(y: NodeId, nd: int, new_key: tuple, via_edge: EdgeId) -> None:
        old_d = dist.get(y)
        if old_d is None or (nd, new_key) < (old_d, paths[y]):
            c.relax_updates += 1
            dist[y] = nd
            paths[y] = new_key
            pred[y] = via_edge
            heapq.heappush(pq, (nd, new_key, y))

    # 边界种子：扫描 S 中每个节点的新图入边（只考察，不遍历干净区）。
    for y in subtree:
        for eid2, x, w in new_snap.incoming(y):
            c.edge_scans += 1  # 一次入边考察
            c.relax_attempts += 1
            if x in subtree:
                continue  # 内部边交由 S 内 Dijkstra 传播
            dx = dist.get(x)
            if dx is None:
                continue
            c.seeds += 1
            offer(y, dx + w, paths[x] + (eid2,), eid2)

    # 在 S 内做标签设定传播；不覆盖干净节点标签（上升更新不可能改进它们）。
    while pq:
        d, path_key, x = heapq.heappop(pq)
        if dist.get(x) != d or paths.get(x) != path_key:
            continue
        c.settled += 1
        for eid2, y, w in new_snap.outgoing(x):
            c.edge_scans += 1
            c.relax_attempts += 1
            if y not in subtree:
                continue
            nd = d + w
            new_key = path_key + (eid2,)
            offer(y, nd, new_key, eid2)

    table = _make_table(old, new_snap, dist, paths, pred)
    return table, affected
