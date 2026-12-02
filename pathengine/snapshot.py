"""不可变图版本（快照）与引用计数回收注册器。

生命周期协议
------------

每次边权 / 可用状态更新都会构造一个新的 :class:`GraphSnapshot`（版本号单调
递增）。快照本身不可变：查询在启动时通过 :meth:`SnapshotRegistry.pin` 取得
一个 :class:`SnapshotLease`（钉住该版本），缓存中的距离表也通过租约持有其
所绑定的快照。

旧版本只有在以下两者都释放后才会被回收（``close`` 清空邻接表并从注册器摘除）：

1. 所有在途查询的启动快照租约（查询取消也会在 ``finally`` 中释放）；
2. 所有缓存条目对该版本的租约（LRU 淘汰或被新版本表替换时释放）。

所有引用计数与回收判定都在注册器同一把锁内完成，因此“缓存淘汰”与“查询
取消释放”并发时，回收决策对引用计数是原子的：只要还有一个租约，旧图就
不会被关闭；而新查询永远只钉住 ``engine.current``，不可能拿到已回收版本，
也就不可能走到已删边上。
"""

from __future__ import annotations

import threading
from typing import Dict, Iterable, List, Optional, Tuple

from .model import Edge, EdgeId, NodeId, PathEngineError


class GraphClosedError(PathEngineError):
    """访问已被回收（close）的旧图快照时抛出——正常流程不应发生。"""


class GraphSnapshot:
    """某一版本的不可变有向图（含不可用边的目录记录，但邻接表只含活跃边）。"""

    __slots__ = (
        "version",
        "nodes",
        "_node_set",
        "_edges",
        "_edge_by_id",
        "_adj",
        "_radj",
        "_closed",
    )

    def __init__(self, version: int, nodes: Iterable[NodeId], edges: Iterable[Edge]):
        self.version = version
        self.nodes: Tuple[NodeId, ...] = tuple(nodes)
        self._node_set = frozenset(self.nodes)
        self._edges: Tuple[Edge, ...] = tuple(edges)
        self._edge_by_id: Dict[EdgeId, Edge] = {e.eid: e for e in self._edges}

        adj: Dict[NodeId, List[Tuple[EdgeId, NodeId, int]]] = {n: [] for n in self.nodes}
        radj: Dict[NodeId, List[Tuple[EdgeId, NodeId, int]]] = {n: [] for n in self.nodes}
        for e in self._edges:
            if not e.active:
                continue
            if e.u not in adj or e.v not in adj:
                # 目录校验应在构建前完成；这里给出明确错误而非 KeyError。
                raise PathEngineError(
                    f"版本 {version} 的边 {e.eid!r} 端点 {e.u!r}->{e.v!r} 不在节点目录中"
                )
            adj[e.u].append((e.eid, e.v, e.weight))
            radj[e.v].append((e.eid, e.u, e.weight))
        # 确定性迭代顺序：先按边 ID，再按目标节点。
        self._adj: Dict[NodeId, Tuple[Tuple[EdgeId, NodeId, int], ...]] = {
            n: tuple(sorted(lst, key=lambda t: (str(t[0]), str(t[1]))))
            for n, lst in adj.items()
        }
        self._radj: Dict[NodeId, Tuple[Tuple[EdgeId, NodeId, int], ...]] = {
            n: tuple(sorted(lst, key=lambda t: (str(t[0]), str(t[1]))))
            for n, lst in radj.items()
        }
        self._closed = False

    # ---- 只读访问 -------------------------------------------------------

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def all_edges(self) -> Tuple[Edge, ...]:
        """全部目录边（含当前不可用边）。"""
        return self._edges

    def has_node(self, node: NodeId) -> bool:
        return node in self._node_set

    def get_edge(self, eid: EdgeId) -> Edge:
        try:
            return self._edge_by_id[eid]
        except KeyError:
            raise PathEngineError(f"版本 {self.version} 中不存在边 {eid!r}") from None

    def active_edges(self) -> Tuple[Edge, ...]:
        return tuple(e for e in self._edges if e.active)

    def outgoing(self, node: NodeId) -> Tuple[Tuple[EdgeId, NodeId, int], ...]:
        if self._closed:
            raise GraphClosedError(f"快照 v{self.version} 已回收，禁止遍历其边")
        return self._adj.get(node, ())

    def incoming(self, node: NodeId) -> Tuple[Tuple[EdgeId, NodeId, int], ...]:
        if self._closed:
            raise GraphClosedError(f"快照 v{self.version} 已回收，禁止遍历其边")
        return self._radj.get(node, ())

    def edge_tail_map(self) -> Dict[EdgeId, NodeId]:
        return {e.eid: e.u for e in self._edges}

    # ---- 回收 -----------------------------------------------------------

    def close(self) -> None:
        """清空重型图数据。幂等；调用方必须保证引用计数已归零。"""
        if self._closed:
            return
        self._closed = True
        self._edges = ()  # type: ignore[assignment]
        self._edge_by_id.clear()
        self._adj.clear()
        self._radj.clear()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "alive"
        return f"GraphSnapshot(version={self.version}, nodes={len(self.nodes)}, {state})"


class SnapshotLease:
    """对某个快照的一次引用（查询钉住或缓存租约）。释放幂等、线程安全。"""

    __slots__ = ("_registry", "version", "snapshot", "_released", "_lock")

    def __init__(self, registry: "SnapshotRegistry", snapshot: GraphSnapshot):
        self._registry = registry
        self.version = snapshot.version
        self.snapshot = snapshot
        self._released = False
        self._lock = threading.Lock()

    @property
    def alive(self) -> bool:
        return not self._released

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        # 注册表内部有自己的锁；在租约锁外调用避免锁顺序问题。
        self._registry.release(self.version)

    def __enter__(self) -> "SnapshotLease":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


class SnapshotRegistry:
    """版本 -> 快照的注册中心，维护引用计数并在归零且非当前版本时回收。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snaps: Dict[int, GraphSnapshot] = {}
        # 只保存正引用计数；注册本身不占引用（计数缺省即 0）。
        self._refs: Dict[int, int] = {}
        self._current_version: Optional[int] = None
        #: 已被回收（close 并摘除）的版本号，按回收顺序。
        self.reclaimed: List[int] = []

    def register(self, snapshot: GraphSnapshot) -> None:
        with self._lock:
            if snapshot.version in self._snaps:
                raise PathEngineError(f"快照版本 {snapshot.version} 重复注册")
            self._snaps[snapshot.version] = snapshot

    def set_current(self, version: int) -> None:
        """标记引擎当前版本；当前版本即使引用归零也不回收（引擎强持有）。"""
        with self._lock:
            self._current_version = version

    def pin(self, version: int) -> SnapshotLease:
        """钉住指定版本并返回租约。版本已回收 / 不存在则报错。"""
        with self._lock:
            snap = self._snaps.get(version)
            if snap is None:
                raise GraphClosedError(f"版本 v{version} 已回收或未注册，无法获取快照")
            self._refs[version] = self._refs.get(version, 0) + 1
            return SnapshotLease(self, snap)

    def pin_snapshot(self, snapshot: GraphSnapshot) -> SnapshotLease:
        with self._lock:
            if self._snaps.get(snapshot.version) is not snapshot:
                raise PathEngineError(f"快照 v{snapshot.version} 未在注册器中登记")
            self._refs[snapshot.version] = self._refs.get(snapshot.version, 0) + 1
            return SnapshotLease(self, snapshot)

    def release(self, version: int) -> None:
        """释放一次引用；若计数归零且不是当前版本，立即回收。"""
        with self._lock:
            refs = self._refs.get(version, 0) - 1
            if refs <= 0:
                self._refs.pop(version, None)
                self._reclaim_locked(version)
            else:
                self._refs[version] = refs

    def maybe_reclaim(self, version: int) -> bool:
        """提交当前版本切换后调用：若旧版本引用已归零则回收。返回是否回收。"""
        with self._lock:
            if self._refs.get(version, 0) > 0:
                return False
            return self._reclaim_locked(version)

    def _reclaim_locked(self, version: int) -> bool:
        snap = self._snaps.get(version)
        if snap is None:
            return False
        if version == self._current_version:
            # 仍是当前版本：引擎与“当前查询”可能正在使用，保留。
            return False
        self._snaps.pop(version, None)
        self._refs.pop(version, None)
        snap.close()
        self.reclaimed.append(version)
        return True

    # ---- 观测 / 测试辅助 -------------------------------------------------

    def refcount(self, version: int) -> int:
        with self._lock:
            return self._refs.get(version, 0)

    def is_alive(self, version: int) -> bool:
        with self._lock:
            return version in self._snaps and not self._snaps[version].closed

    def get(self, version: int) -> Optional[GraphSnapshot]:
        with self._lock:
            return self._snaps.get(version)

    def alive_versions(self) -> Tuple[int, ...]:
        with self._lock:
            return tuple(sorted(self._snaps.keys()))

    def reclaimed_versions(self) -> Tuple[int, ...]:
        with self._lock:
            return tuple(self.reclaimed)

    def stats(self) -> dict:
        with self._lock:
            return {
                "alive_versions": tuple(sorted(self._snaps.keys())),
                "refcounts": dict(self._refs),
                "current_version": self._current_version,
                "reclaimed": tuple(self.reclaimed),
            }
