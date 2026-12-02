"""源距离表（SSSP 缓存条目）与成本计数。

``SourceTable`` 是某个源点在某个图版本上的完整单源最短路径标签：

* ``dist[n]``   —— 到节点 ``n`` 的最短权值；
* ``paths[n]``  —— 规范（决胜后）最短路径的边 ID 元组；
* ``pred_edge[n]`` —— 规范路径上进入 ``n`` 的最后一条边；
* ``tree_children[n]`` —— 规范最短路树中 ``n`` 的子节点。

表一经发布即视为不可变；增量推进时复制映射并生成新表，
未受影响的标签以共享/复制方式“借用”到新版本。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple

from .model import EdgeId, NodeId


@dataclass
class CostCounters:
    """一次算法执行的工作计数（成本对比的统一度量）。"""

    edge_scans: int = 0        # 检查的邻接表项数量（每条出/入边的一次考察）
    relax_attempts: int = 0    # 松弛尝试次数
    relax_updates: int = 0     # 标签被更优键替换的次数（含等代价字典序改进）
    settled: int = 0           # 定稿（从优先队列取出且非陈旧）的节点数
    seeds: int = 0             # 增量种子数
    subtree_size: int = 0      # 按边追踪出的受影响子树节点数
    borrowed: bool = False     # 是否整张表未受影响、直接借用
    elapsed_ns: int = 0        # 纯算法墙钟时间（不含锁/调度）

    def add(self, other: "CostCounters") -> None:
        """累加数值型工作计数（``borrowed`` 是逐步骤标志，不合并）。"""
        self.edge_scans += other.edge_scans
        self.relax_attempts += other.relax_attempts
        self.relax_updates += other.relax_updates
        self.settled += other.settled
        self.seeds += other.seeds
        self.subtree_size += other.subtree_size
        self.elapsed_ns += other.elapsed_ns

    def as_dict(self) -> dict:
        return {
            "edge_scans": self.edge_scans,
            "relax_attempts": self.relax_attempts,
            "relax_updates": self.relax_updates,
            "settled": self.settled,
            "seeds": self.seeds,
            "subtree_size": self.subtree_size,
            "borrowed": self.borrowed,
            "elapsed_ms": round(self.elapsed_ns / 1_000_000, 4),
        }


@dataclass(frozen=True)
class SourceTable:
    source: NodeId
    version: int
    dist: Mapping[NodeId, int]
    paths: Mapping[NodeId, Tuple[EdgeId, ...]]
    pred_edge: Mapping[NodeId, EdgeId]
    tree_children: Mapping[NodeId, Tuple[NodeId, ...]] = field(default_factory=dict)

    def cost_to(self, target: NodeId) -> Optional[int]:
        return self.dist.get(target)

    def path_to(self, target: NodeId) -> Optional[Tuple[EdgeId, ...]]:
        return self.paths.get(target)

    def reachable_nodes(self) -> Tuple[NodeId, ...]:
        return tuple(self.dist.keys())


def build_tree_children(
    pred_edge: Mapping[NodeId, EdgeId],
    edge_tail: Mapping[EdgeId, NodeId],
) -> Dict[NodeId, Tuple[NodeId, ...]]:
    """由 ``节点 -> 入树边`` 与 ``边 -> 尾节点`` 构造最短路树的子节点表。"""
    children: Dict[NodeId, list] = {}
    for node, eid in pred_edge.items():
        parent = edge_tail.get(eid)
        if parent is None:
            continue
        children.setdefault(parent, []).append(node)
    return {node: tuple(sorted(kids, key=_sort_key)) for node, kids in children.items()}


def subtree_nodes(root: NodeId, tree_children: Mapping[NodeId, Tuple[NodeId, ...]]) -> set:
    """沿最短路树收集 ``root`` 子树的全部节点（含 root）。"""
    seen: set = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(tree_children.get(node, ()))
    return seen


def tables_equal(a: SourceTable, b: SourceTable) -> bool:
    """比较两张表的距离与规范路径是否完全一致（基准 parity 校验）。"""
    if a.source != b.source or a.version != b.version:
        # 版本号不同也允许比较标签内容；调用方通常比较同版本产物。
        pass
    if dict(a.dist) != dict(b.dist):
        return False
    if dict(a.paths) != dict(b.paths):
        return False
    if dict(a.pred_edge) != dict(b.pred_edge):
        return False
    return True


def _sort_key(x: object):
    # 节点 ID 可能是 str/int；统一转字符串保证可排序且确定。
    return str(x)
