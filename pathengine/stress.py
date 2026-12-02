"""缓存淘汰 × 查询取消并发下的旧图回收演练。

包含两层验证：

1. :func:`deterministic_evict_cancel_race`：用生产组件（``SnapshotRegistry``、
   ``DistanceCache``、``QuerySession``）精确构造同一旧版本 v1 的两个租约——
   缓存条目持有一个、被回调阻塞在 Dijkstra 定稿点的在途查询持有一个；
   随后“缓存淘汰释放租约”与“取消后查询线程在 finally 中释放租约”在
   屏障处并发。断言 v1 仅在两个租约都释放后才被 close/摘除，且全过程
   没有遍历已关闭快照，回收后新查询仍正常。

2. :func:`threaded_stress`：写线程持续更新、多个查询线程并发查询并随机
   取消、缓存容量故意调小以持续淘汰；结束后断言除当前版本外所有旧版本
   均已回收，且所有成功返回的路径都通过了启动快照一致性校验。
"""

from __future__ import annotations

import random
import threading
from typing import Any, Dict, List

from .engine import PathEngine
from .model import CancelToken, Edge, QueryCancelled
from .snapshot import GraphClosedError


def race_graph():
    """与样例同构的小图节点/边（含三条等权路径）。"""
    nodes = ["S", "A", "B", "C", "D", "T"]
    edges = [
        Edge("e01", "S", "A", 2), Edge("e02", "A", "T", 4),
        Edge("e03", "S", "B", 2), Edge("e04", "B", "T", 3),
        Edge("e05", "S", "C", 1), Edge("e06", "C", "D", 1),
        Edge("e07", "D", "T", 3), Edge("e08", "A", "C", 1),
        Edge("e09", "B", "D", 1), Edge("e10", "C", "T", 6),
    ]
    return nodes, edges


def deterministic_evict_cancel_race(iterations: int = 50) -> Dict[str, Any]:
    """重复制造“缓存淘汰”与“查询取消释放”并发回收同一旧图的竞态。"""
    from .cache import DistanceCache
    from .dijkstra import dijkstra_sssp
    from .engine import QuerySession
    from .snapshot import GraphSnapshot

    races = 0
    errors: List[str] = []
    reclaimed_seen: List[int] = []

    for it in range(iterations):
        nodes, edges = race_graph()
        eng = PathEngine(nodes, edges, max_cached_sources=2)

        # v1 是一个已被取代的旧版本（v2 被标记为注册器当前版本）。
        old_snap = GraphSnapshot(1, nodes, edges)
        eng.registry.register(old_snap)
        cur_snap = GraphSnapshot(2, nodes, edges)
        eng.registry.register(cur_snap)
        eng.registry.set_current(2)

        # 缓存条目真实绑定 v1：表在 v1 上计算，put 取得 v1 租约。
        table_v1 = dijkstra_sssp(old_snap, "S")
        race_cache = DistanceCache(eng.registry, max_sources=8)
        race_cache.put("S", table_v1, old_snap)
        if eng.registry.refcount(1) != 1:
            errors.append(f"iter {it}: 缓存 put 后 v1 refcount 应为 1")

        # 在途查询会话钉住 v1；Dijkstra 在源点定稿后阻塞（查询租约）。
        token = CancelToken()
        lease = eng.registry.pin_snapshot(old_snap)
        session = QuerySession(eng, lease, old_snap, "S", token)

        entered = threading.Event()
        proceed = threading.Event()

        def hook(_node, _dist):
            entered.set()
            if not proceed.wait(timeout=10):
                errors.append(f"iter {it}: hook 等待超时")

        query_error: List[BaseException] = []

        def query_worker():
            try:
                session.path("T", use_cache=False, on_settle=hook)
            except QueryCancelled:
                pass
            except BaseException as exc:  # 记录任何非取消异常（尤其是 GraphClosedError）
                query_error.append(exc)
            finally:
                session.close()

        qt = threading.Thread(target=query_worker, name=f"query-{it}")
        qt.start()
        if not entered.wait(timeout=10):
            errors.append(f"iter {it}: 查询未进入 Dijkstra")
            proceed.set()
            qt.join(timeout=5)
            continue

        # 此刻 v1 引用计数 = 缓存租约 1 + 查询租约 1。
        if eng.registry.refcount(1) != 2:
            errors.append(f"iter {it}: 预期 v1 refcount=2，实际 {eng.registry.refcount(1)}")

        barrier = threading.Barrier(2)
        evict_error: List[BaseException] = []

        def evictor():
            try:
                barrier.wait(timeout=5)
                race_cache.evict("S")  # 缓存淘汰：释放缓存对 v1 的租约
            except BaseException as exc:
                evict_error.append(exc)

        et = threading.Thread(target=evictor, name=f"evict-{it}")
        et.start()

        # 与淘汰并发：取消查询并放行阻塞点；查询线程退出时在 finally 释放租约。
        try:
            barrier.wait(timeout=5)
        except threading.BrokenBarrierError:
            errors.append(f"iter {it}: 屏障破裂")
        token.cancel()
        proceed.set()

        et.join(timeout=5)
        qt.join(timeout=10)
        if et.is_alive() or qt.is_alive():
            errors.append(f"iter {it}: 线程未结束")

        for exc in query_error + evict_error:
            if isinstance(exc, GraphClosedError):
                errors.append(f"iter {it}: 遍历已关闭旧图: {exc!r}")
            else:
                errors.append(f"iter {it}: 意外异常 {type(exc).__name__}: {exc!r}")

        # 两个租约都释放后，v1 必须已被回收并清空。
        if eng.registry.is_alive(1):
            errors.append(f"iter {it}: v1 未被回收: {eng.registry.stats()}")
        if not old_snap.closed:
            errors.append(f"iter {it}: v1 快照未执行 close 清空")
        try:
            old_snap.outgoing("S")
            errors.append(f"iter {it}: 已回收快照仍可遍历")
        except GraphClosedError:
            pass

        # 新查询走引擎自身当前版本 v0，必须成功且路径通过一致性校验。
        try:
            fresh = eng.query("S", "T")
            if fresh.cost is None or not fresh.edges:
                errors.append(f"iter {it}: 新查询结果异常: {fresh}")
        except Exception as exc:
            errors.append(f"iter {it}: 回收后新查询失败: {type(exc).__name__} {exc}")

        reclaimed_seen.extend(eng.registry.reclaimed_versions())
        eng.close()
        races += 1

    return {
        "races": races,
        "errors": errors,
        "reclaimed_versions": sorted(set(reclaimed_seen)),
        "ok": not errors,
    }


def threaded_stress(
    *,
    rows: int = 24,
    cols: int = 24,
    writers: int = 1,
    readers: int = 8,
    updates_per_writer: int = 40,
    queries_per_reader: int = 25,
    cache_size: int = 4,
    seed: int = 1303,
) -> Dict[str, Any]:
    """多线程写/读/取消 + 小缓存淘汰的压力测试。"""
    from .benchmark import grid_graph

    nodes, edges, update_script = grid_graph(
        rows, cols, seed=seed, update_count=max(updates_per_writer, 24)
    )
    eng = PathEngine(nodes, edges, max_cached_sources=cache_size)
    rng = random.Random(seed + 1)

    unexpected: List[str] = []
    successes = 0
    cancelled = 0
    lock = threading.Lock()
    stop = threading.Event()

    def writer(wid: int):
        for i in range(updates_per_writer):
            if stop.is_set():
                return
            u = update_script[(wid * 7 + i) % len(update_script)]
            try:
                eng.update_edge(u["eid"], **{k: v for k, v in u.items() if k != "eid"})
            except Exception as exc:  # 网格脚本权重均合法，不应出现
                with lock:
                    unexpected.append(f"writer{wid} update {u['eid']}: {type(exc).__name__} {exc}")

    def reader(rid: int):
        nonlocal successes, cancelled
        for i in range(queries_per_reader):
            if stop.is_set():
                return
            src = rng.choice(nodes)
            dst = rng.choice(nodes)
            token = CancelToken()
            # 约 35% 的查询在启动后很快被取消；其余完整执行。
            canceler = None
            if rng.random() < 0.35:
                canceler = threading.Timer(rng.uniform(0.0, 0.004), token.cancel)
                canceler.daemon = True
                canceler.start()
            try:
                result = eng.query(src, dst, token=token)
                if result.reachable:
                    with lock:
                        successes += 1
            except QueryCancelled:
                with lock:
                    cancelled += 1
            except GraphClosedError as exc:
                with lock:
                    unexpected.append(f"reader{rid}: 访问已回收快照: {exc}")
            except Exception as exc:
                with lock:
                    unexpected.append(
                        f"reader{rid} query {src}->{dst}: {type(exc).__name__} {exc}"
                    )
            finally:
                if canceler is not None:
                    canceler.cancel()

    threads: List[threading.Thread] = []
    for w in range(writers):
        threads.append(threading.Thread(target=writer, args=(w,), name=f"writer-{w}"))
    for r in range(readers):
        threads.append(threading.Thread(target=reader, args=(r,), name=f"reader-{r}"))
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    alive = [t.name for t in threads if t.is_alive()]
    if alive:
        stop.set()
        unexpected.append(f"线程超时未结束: {alive}")

    # 静默期：所有会话已关闭、缓存条目停留在当前版本；旧版本应全部回收。
    current = eng.current_version()
    alive_versions = eng.registry.alive_versions()
    reclaimed = eng.registry.reclaimed_versions()
    reclaim_ok = alive_versions == (current,)
    if not reclaim_ok:
        unexpected.append(
            f"结束后仍有旧版本存活: alive={alive_versions} current={current} "
            f"refcounts={eng.registry.stats()['refcounts']}"
        )
    # 版本 0..current-1 应每个都被回收过一次。
    missing = [v for v in range(0, current) if v not in reclaimed]
    if missing:
        unexpected.append(f"以下旧版本未进入回收记录: {missing[:10]} ...")

    cache_stats = eng.cache.stats()
    eng.close()

    return {
        "successes": successes,
        "cancelled": cancelled,
        "current_version": current,
        "alive_versions": alive_versions,
        "reclaimed_count": len(reclaimed),
        "cache_evictions": cache_stats["evictions"],
        "cache_hits": cache_stats["hits"],
        "cache_misses": cache_stats["misses"],
        "reclaim_ok": reclaim_ok and not missing,
        "errors": unexpected,
        "ok": not unexpected,
    }
