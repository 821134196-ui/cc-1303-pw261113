"""PathEngine：面向运行时更新的增量路径引擎门面。

线程模型
--------

* 更新由 ``_update_lock`` 串行化：每次 ``update_edge`` 产生恰好一个新版本；
* ``_commit_lock`` 只保护“当前版本指针”的切换与查询启动时的快照钉取，
  昂贵的增量传播在锁外执行，因此查询可以与更新并发；
* 每个查询会话在启动时钉住当前快照版本，整个计算只读取该不可变快照；
  取消是协作式的，租约在会话 ``close`` / 上下文退出时释放；
* 缓存表按源维护并在每次更新时增量推进；新查询在当前版本命中缓存即可
  借用未受影响的距离结果，未命中则在钉住的快照上整源 Dijkstra 并回填。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Tuple

from .cache import DistanceCache
from .dijkstra import dijkstra_sssp
from .impact import ImpactOutcome, advance_source_table
from .model import (
    MAX_WEIGHT,
    CancelToken,
    Edge,
    PathEngineError,
    PathResult,
    QueryCancelled,
    validate_weight,
)
from .snapshot import GraphSnapshot, SnapshotLease, SnapshotRegistry
from .table import CostCounters, SourceTable


_UNSET = object()


@dataclass
class UpdateReport:
    """一次边更新的结果与逐源增量成本。"""

    version: int
    changed: bool
    eid: Optional[Any]
    outcomes: Tuple[ImpactOutcome, ...] = ()
    elapsed_ns: int = 0

    def total_counters(self) -> CostCounters:
        total = CostCounters()
        for outcome in self.outcomes:
            total.add(outcome.counters)
        return total

    def summary(self) -> dict:
        total = self.total_counters()
        return {
            "version": self.version,
            "changed": self.changed,
            "edge": self.eid,
            "sources_advanced": len(self.outcomes),
            "kinds": [o.kind for o in self.outcomes],
            "cost": total.as_dict(),
            "advance_ms": round(self.elapsed_ns / 1_000_000, 4),
        }


class QuerySession:
    """一次查询的快照句柄：固定启动版本，支持协作取消与显式释放。"""

    def __init__(
        self,
        engine: "PathEngine",
        lease: SnapshotLease,
        snapshot: GraphSnapshot,
        source: Any,
        token: CancelToken,
    ):
        self._engine = engine
        self._lease = lease
        self.snapshot = snapshot
        self.version = snapshot.version
        self.source = source
        self.token = token
        self._closed = False

    def cancel(self) -> None:
        """请求取消（异步：计算在下个检查点退出并释放本会话租约）。"""
        self.token.cancel()

    @property
    def cancelled(self) -> bool:
        return self.token.cancelled

    def sssp(
        self,
        *,
        use_cache: bool = True,
        on_settle=None,
        counters: Optional[CostCounters] = None,
    ) -> SourceTable:
        """取得源点在本会话启动版本上的完整距离表。

        优先借用当前版本缓存中同版本的增量表；否则在钉住的快照上运行
        确定性 Dijkstra。仅当计算期间引擎当前版本未前进时才回填共享缓存，
        避免旧版本结果覆盖新表。
        """
        if self._closed:
            raise PathEngineError("查询会话已关闭")
        self.token.raise_if_cancelled()

        if use_cache:
            table = self._engine.cache.get_current(self.source, self.version)
            if table is not None:
                return table

        table = dijkstra_sssp(
            self.snapshot,
            self.source,
            token=self.token,
            on_settle=on_settle,
            counters=counters,
        )
        # 仅当会话启动版本仍是引擎当前版本时才回填共享缓存；
        # 版本校验与写入在引擎发布闸门内原子完成，避免旧表覆盖新推进结果。
        if use_cache:
            self._engine.publish_table(self.version, self.source, table, self.snapshot)
        return table

    def path(
        self,
        target: Any,
        *,
        use_cache: bool = True,
        on_settle=None,
        counters: Optional[CostCounters] = None,
    ) -> PathResult:
        """返回 ``source -> target`` 的规范最短路径（结果经过快照一致性校验）。"""
        table = self.sssp(
            use_cache=use_cache, on_settle=on_settle, counters=counters
        )
        edges = table.paths.get(target)
        if edges is None:
            return PathResult(
                source=self.source, target=target, version=self.version, cost=None
            )

        nodes: List[Any] = [self.source]
        for eid in edges:
            edge = self.snapshot.get_edge(eid)  # 若边已被回收/删除会在此显式报错
            nodes.append(edge.v)

        result = PathResult(
            source=self.source,
            target=target,
            version=self.version,
            cost=table.dist[target],
            edges=tuple(edges),
            nodes=tuple(nodes),
        )
        _validate_result(result, self.snapshot)
        return result

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._lease.release()

    def __enter__(self) -> "QuerySession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _validate_result(result: PathResult, snap: GraphSnapshot) -> None:
    """校验路径与启动快照一致：边存在、首尾相接、权值和等于报告 cost。

    这是“不允许新结果走到已删边上”的最后一道断言：任何不一致都以
    :class:`PathEngineError` 暴露，而不是返回错误路径。
    """
    if result.cost is None:
        return
    if not result.edges:
        if result.source != result.target or result.cost != 0:
            raise PathEngineError(f"空路径但 cost={result.cost}: {result.source}->{result.target}")
        return
    expected_cost = 0
    current = result.source
    for i, eid in enumerate(result.edges):
        edge = snap.get_edge(eid)
        if not edge.active:
            raise PathEngineError(
                f"路径 v{result.version} 使用了不可用/已删边 {eid!r}"
            )
        if edge.u != current:
            raise PathEngineError(
                f"路径在第 {i} 条边 {eid!r} 处不衔接：期望从 {current!r} 出发，"
                f"实际边尾为 {edge.u!r}"
            )
        expected_cost += edge.weight
        current = edge.v
    if current != result.target:
        raise PathEngineError(
            f"路径终点 {current!r} 与目标 {result.target!r} 不一致"
        )
    if expected_cost != result.cost:
        raise PathEngineError(
            f"路径权值和 {expected_cost} 与距离标签 {result.cost} 不一致"
        )


class PathEngine:
    """增量路径引擎。

    :param nodes: 节点 ID 序列。
    :param edges: :class:`Edge` 序列（权重会按 ``weight_max`` 再次校验）。
    :param max_cached_sources: 每个源距离缓存的 LRU 容量。
    """

    def __init__(
        self,
        nodes: Iterable[Any],
        edges: Iterable[Edge],
        *,
        max_cached_sources: int = 16,
        weight_max: int = MAX_WEIGHT,
    ):
        self.weight_max = weight_max
        nodes_tuple = tuple(nodes)
        node_set = frozenset(nodes_tuple)

        edge_list: List[Edge] = []
        seen_eids = set()
        for edge in edges:
            if edge.eid in seen_eids:
                raise PathEngineError(f"边 ID 重复: {edge.eid!r}")
            seen_eids.add(edge.eid)
            validate_weight(edge.weight, self.weight_max)
            if edge.u not in node_set or edge.v not in node_set:
                raise PathEngineError(f"边 {edge.eid!r} 端点不在节点目录中")
            edge_list.append(edge)

        self.registry = SnapshotRegistry()
        self.cache = DistanceCache(self.registry, max_sources=max_cached_sources)

        self._update_lock = threading.Lock()
        self._commit_lock = threading.RLock()
        #: 缓存发布闸门：写线程的“推进全部缓存源 + 提交当前版本”与
        #: 查询线程的“回填缓存”互斥，保证缓存里不会混入跨版本旧表。
        self._publish_lock = threading.Lock()
        #: 单调版本序号，每次产生变更尝试都递增，失败也不复用版本号。
        self._version_seq = 0
        self._current = GraphSnapshot(0, nodes_tuple, edge_list)
        self.registry.register(self._current)
        self.registry.set_current(0)

        self.history: List[UpdateReport] = []
        self._closed = False

    # ---- 版本与会话 -----------------------------------------------------

    def current_version(self) -> int:
        with self._commit_lock:
            return self._current.version

    def current_snapshot(self) -> GraphSnapshot:
        with self._commit_lock:
            return self._current

    def begin_session(
        self,
        source: Any,
        *,
        token: Optional[CancelToken] = None,
    ) -> QuerySession:
        """启动一个查询会话：原子地钉住当前版本（启动版本）。"""
        if self._closed:
            raise PathEngineError("引擎已关闭")
        if not self.current_snapshot().has_node(source):
            raise KeyError(f"源节点 {source!r} 不在图中")
        with self._commit_lock:
            snap = self._current
            lease = self.registry.pin_snapshot(snap)
        return QuerySession(self, lease, snap, source, token or CancelToken())

    def query(
        self,
        source: Any,
        target: Any,
        *,
        token: Optional[CancelToken] = None,
        use_cache: bool = True,
        on_settle=None,
        counters: Optional[CostCounters] = None,
    ) -> PathResult:
        """便捷点到点查询：等价于 ``with begin_session(source) as s: s.path(target)``。"""
        with self.begin_session(source, token=token) as session:
            return session.path(
                target, use_cache=use_cache, on_settle=on_settle, counters=counters
            )

    def sssp(
        self,
        source: Any,
        *,
        token: Optional[CancelToken] = None,
        use_cache: bool = True,
    ) -> SourceTable:
        """便捷单源全距离查询。"""
        with self.begin_session(source, token=token) as session:
            return session.sssp(use_cache=use_cache)

    def publish_table(
        self,
        session_version: int,
        source: Any,
        table: SourceTable,
        snapshot: GraphSnapshot,
    ) -> bool:
        """查询计算完成后尝试把表回填共享缓存。

        在发布闸门 + 提交锁内重新确认会话版本仍是当前版本；若更新已经
        提交到更新版本，则放弃回填（该旧版本表只服务于本会话结果）。
        返回是否写入。
        """
        with self._publish_lock:
            with self._commit_lock:
                if self._current.version != session_version:
                    return False
                self.cache.put(source, table, snapshot)
                return True

    # ---- 运行时更新 -----------------------------------------------------

    def update_edge(
        self,
        eid: Any,
        *,
        weight: Any = _UNSET,
        active: Any = _UNSET,
    ) -> UpdateReport:
        """更新一条边的权值和/或可用状态，产生下一版本并增量推进所有缓存源。

        非法权重在创建新版本之前被 :class:`WeightValidationError` 拒绝。
        若有效状态与当前完全相同，则返回 ``changed=False`` 的报告且不建版本。
        """
        if self._closed:
            raise PathEngineError("引擎已关闭")
        with self._update_lock:
            with self._commit_lock:
                old_snap = self._current

            old_edge = old_snap.get_edge(eid)  # 未知 eid 直接报错

            if weight is not _UNSET:
                new_weight = validate_weight(weight, self.weight_max)
            else:
                new_weight = old_edge.weight

            if active is not _UNSET:
                if not isinstance(active, bool):
                    raise PathEngineError("active 必须是 bool")
                new_active = active
            else:
                new_active = old_edge.active

            if new_weight == old_edge.weight and new_active == old_edge.active:
                report = UpdateReport(
                    version=old_snap.version, changed=False, eid=eid, outcomes=()
                )
                self.history.append(report)
                return report

            new_edge = old_edge.with_state(weight=new_weight, active=new_active)
            new_edges = tuple(
                new_edge if edge.eid == eid else edge for edge in old_snap.all_edges()
            )
            # 单调分配版本号：即使本次推进异常，版本号也永不复用。
            self._version_seq += 1
            new_version = self._version_seq
            new_snap = GraphSnapshot(new_version, old_snap.nodes, new_edges)
            self.registry.register(new_snap)

            # 推进所有已缓存源 + 提交当前指针，整体置于发布闸门内，
            # 与查询回填互斥，保证缓存表版本与当前版本一致。
            outcomes: List[ImpactOutcome] = []
            t0 = time.perf_counter_ns()
            with self._publish_lock:
                for src in self.cache.sources():
                    old_table = self.cache.peek_table(src)
                    if old_table is None or old_table.version != old_snap.version:
                        # 防御：被淘汰/历史失败遗留的异版本表不参与本次推进。
                        continue
                    outcome = advance_source_table(old_table, old_snap, new_snap, eid)
                    self.cache.put(src, outcome.table, new_snap)
                    outcomes.append(outcome)

                with self._commit_lock:
                    self._current = new_snap
                    self.registry.set_current(new_snap.version)
            advance_ns = time.perf_counter_ns() - t0

            # 旧版本若已无任何查询/缓存租约，立即回收旧图。
            self.registry.maybe_reclaim(old_snap.version)

            report = UpdateReport(
                version=new_snap.version,
                changed=True,
                eid=eid,
                outcomes=tuple(outcomes),
                elapsed_ns=advance_ns,
            )
            self.history.append(report)
            return report

    # ---- 运维 / 观测 ----------------------------------------------------

    def force_reclaim(self) -> Tuple[int, ...]:
        """尝试回收所有非当前且引用归零的版本，返回新回收的版本号。"""
        reclaimed_before = set(self.registry.reclaimed_versions())
        for version in self.registry.alive_versions():
            if version != self.current_version():
                self.registry.maybe_reclaim(version)
        return tuple(v for v in self.registry.reclaimed_versions() if v not in reclaimed_before)

    def stats(self) -> dict:
        return {
            "current_version": self.current_version(),
            "cache": self.cache.stats(),
            "registry": self.registry.stats(),
            "updates": len([r for r in self.history if r.changed]),
        }

    def close(self) -> None:
        """释放缓存租约（查询会话应先各自关闭）。"""
        self._closed = True
        self.cache.clear()

    def __enter__(self) -> "PathEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
