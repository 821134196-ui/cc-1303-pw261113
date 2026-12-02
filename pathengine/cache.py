"""有界 LRU 源距离缓存。

缓存以源节点为键，每个条目保存该源在**某个图版本**上的 :class:`SourceTable`，
并通过 :class:`SnapshotLease` 持有其所绑定快照的一个引用。

* 新查询在当前版本命中缓存时直接借用增量维护好的距离结果；
* 增量更新会把每个已缓存源的表推进到新版本并替换条目（旧租约随之释放）；
* 容量超限时按 LRU 淘汰最久未用条目并释放租约——若该旧版本已无查询钉住，
  注册器随即回收旧图。

缓存自身的锁只保护字典结构；表对象发布后不可变，调用方可在锁外安全使用。
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Optional

from .model import NodeId
from .snapshot import GraphSnapshot, SnapshotRegistry, SnapshotLease
from .table import SourceTable


@dataclass
class CacheEntry:
    source: NodeId
    table: SourceTable
    lease: SnapshotLease
    uses: int = 0


class DistanceCache:
    def __init__(self, registry: SnapshotRegistry, max_sources: int = 16):
        if max_sources < 1:
            raise ValueError("max_sources 必须 >= 1")
        self.registry = registry
        self.max_sources = max_sources
        self._lock = threading.RLock()
        self._entries: "OrderedDict[NodeId, CacheEntry]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.eviction_count = 0
        self.put_count = 0

    # ---- 读取 -----------------------------------------------------------

    def get_current(self, source: NodeId, version: int) -> Optional[SourceTable]:
        """返回源 ``source`` 在版本 ``version`` 上的表；版本不匹配 / 不存在则 None。"""
        with self._lock:
            entry = self._entries.get(source)
            if entry is None:
                self.misses += 1
                return None
            if entry.table.version != version:
                # 缓存只保留每个源的最新推进表；旧版本查询走钉住快照重算。
                self.misses += 1
                return None
            self._entries.move_to_end(source)
            entry.uses += 1
            self.hits += 1
            return entry.table

    def peek_table(self, source: NodeId) -> Optional[SourceTable]:
        """不加版本判断地取当前发布表（增量推进用）。"""
        with self._lock:
            entry = self._entries.get(source)
            return entry.table if entry else None

    def sources(self) -> List[NodeId]:
        with self._lock:
            return list(self._entries.keys())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    # ---- 写入 / 淘汰 ----------------------------------------------------

    def put(self, source: NodeId, table: SourceTable, snapshot: GraphSnapshot) -> CacheEntry:
        """发布（或替换）一个源表，并为其绑定的快照获取租约。

        若源已有旧条目，先释放旧租约；随后按 LRU 容量淘汰最久未用条目。
        """
        with self._lock:
            old = self._entries.pop(source, None)
            if old is not None:
                old.lease.release()

            lease = self.registry.pin_snapshot(snapshot)
            entry = CacheEntry(source=source, table=table, lease=lease)
            self._entries[source] = entry
            self.put_count += 1

            while len(self._entries) > self.max_sources:
                _, evicted = self._entries.popitem(last=False)
                evicted.lease.release()
                self.eviction_count += 1
            return entry

    def evict(self, source: NodeId) -> bool:
        """显式淘汰一个源条目并释放其快照租约。返回是否存在。"""
        with self._lock:
            entry = self._entries.pop(source, None)
            if entry is None:
                return False
            entry.lease.release()
            self.eviction_count += 1
            return True

    def clear(self) -> None:
        """清空全部条目并释放所有租约（引擎关闭 / 测试用）。"""
        with self._lock:
            for entry in self._entries.values():
                entry.lease.release()
            self._entries.clear()

    def stats(self) -> dict:
        with self._lock:
            return {
                "size": len(self._entries),
                "max_sources": self.max_sources,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.eviction_count,
                "put_count": self.put_count,
                "versions": {str(s): e.table.version for s, e in self._entries.items()},
            }
