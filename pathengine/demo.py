"""端到端演示：``python -m pathengine.demo``

依次展示：
  1. 样例中的等长（等权）路径与确定性决胜；
  2. 越界权重被域校验拒绝（且不产生新版本）；
  3. 运行时更新 + 增量推进（按边追踪影响）与缓存借用；
  4. 旧查询按启动版本读取（MVCC 快照隔离），新查询借用最新结果；
  5. 按边追踪 vs 整源重算的成本对比（样例 + 50x50 网格）；
  6. 缓存淘汰 × 查询取消并发下的旧图回收演练。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

from .benchmark import (
    format_report,
    grid_graph,
    load_sample,
    run_comparison,
    sample_to_graph,
)
from .engine import PathEngine
from .model import WeightValidationError, validate_weight
from .oracle import equal_cost_shortest_paths
from .stress import deterministic_evict_cancel_race, threaded_stress


def _print_title(text: str) -> None:
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def demo_samples_and_bounds(spec: Dict[str, Any]) -> None:
    _print_title("1. 样例：等长路径与越界权重")
    nodes, edges = sample_to_graph(spec)
    engine = PathEngine(nodes, edges, max_cached_sources=16, weight_max=spec["weight_max"])
    snap0 = engine.current_snapshot()

    equal = equal_cost_shortest_paths(snap0, spec["source"], spec["target"])
    print(f"初始版本 v0 中 S->T 的全部等权最短路径（共 {len(equal)} 条，费用均为 {equal[0][0]}）：")
    for cost, eids, nids in equal:
        print(f"  cost={cost} hops={len(eids)} edges={list(eids)} nodes={list(nids)}")
    first = engine.query(spec["source"], spec["target"])
    print(f"引擎确定性选择: {first.describe()}")
    assert list(first.edges) == ["e01", "e02"], "初始规范路径应为字典序最小的 e01-e02"

    print("\n越界 / 非法权重校验：")
    rejected = 0
    for case in spec["out_of_bounds_cases"]:
        try:
            validate_weight(case["weight"], spec["weight_max"])
        except WeightValidationError as exc:
            ok = exc.code == case["expected_code"]
            rejected += 1
            print(
                f"  [{case['label']:<16}] value={case['weight']!r:<22} -> "
                f"拒绝 code={exc.code:<14} 期望={case['expected_code']:<14} {'OK' if ok else 'MISMATCH'}"
            )
            assert ok, f"用例 {case['label']} 错误码不符"
        else:
            raise AssertionError(f"越界权重未被拒绝: {case}")
    assert rejected == len(spec["out_of_bounds_cases"])

    # 非法更新不得产生新版本。
    before = engine.current_version()
    try:
        engine.update_edge("e01", weight=9_999_999_999)
    except WeightValidationError:
        pass
    assert engine.current_version() == before, "非法权重更新不应创建版本"
    print(f"  非法 update_edge(e01, 9_999_999_999) 被拒绝，版本仍为 v{before}（未产生脏版本）")
    engine.close()


def demo_updates_and_isolation(spec: Dict[str, Any]) -> Dict[str, Any]:
    _print_title("2. 运行时更新：增量追踪、缓存借用与启动版本隔离")
    nodes, edges = sample_to_graph(spec)
    engine = PathEngine(nodes, edges, max_cached_sources=16, weight_max=spec["weight_max"])
    src, dst = spec["source"], spec["target"]

    # 先查询一次，使源 S 的距离表进入缓存（v0）。
    r0 = engine.query(src, dst)
    print(f"更新前: {r0.describe()}")

    # 一个在 v0 启动的长生命周期会话：更新期间它必须始终读到 v0。
    old_session = engine.begin_session(src)
    assert old_session.version == 0

    print("\n逐条应用更新脚本（引擎对缓存源 S 做按边影响追踪）：")
    for upd in spec["updates"]:
        report = engine.update_edge(
            upd["eid"],
            **{k: v for k, v in upd.items() if k in ("weight", "active")},
        )
        outcome = report.outcomes[0] if report.outcomes else None
        if outcome is not None:
            c = outcome.counters
            print(
                f"  v{report.version} 更新 {upd['eid']:<4} {outcome.kind:<20} "
                f"扫描边={c.edge_scans:>3} 松弛更新={c.relax_updates:>2} "
                f"子树={c.subtree_size:>2} borrowed={c.borrowed!s:<5} | {upd['scene']}"
            )
        else:
            print(f"  v{report.version} 更新 {upd['eid']}: 无缓存源推进")

    # 旧会话仍按启动版本 v0 读取。
    old_result = old_session.path(dst)
    print(f"\n旧会话（启动于 v0）在全部更新后查询: {old_result.describe()}")
    assert old_result.version == 0 and old_result.cost == 5 and list(old_result.edges) == ["e01", "e02"]
    old_session.close()

    # 新查询在最新版本 v7 命中增量维护的缓存表，借用未受影响标签。
    new_result = engine.query(src, dst)
    print(f"新查询（当前 v{engine.current_version()}）: {new_result.describe()}")
    assert new_result.version == 7 and new_result.cost == 2 and list(new_result.edges) == ["e05", "e10"]

    cache_stats = engine.cache.stats()
    print(f"\n缓存统计: hits={cache_stats['hits']} misses={cache_stats['misses']} "
          f"evictions={cache_stats['evictions']} size={cache_stats['size']}")
    print(f"注册器回收记录: {engine.registry.reclaimed_versions()}")
    engine.close()
    return {"old_result": old_result.describe(), "new_result": new_result.describe()}


def demo_benchmarks(spec: Dict[str, Any]) -> Dict[str, Any]:
    _print_title("3. 成本对比：按边追踪影响 vs 整源重算")
    nodes, edges = sample_to_graph(spec)

    sample_report = run_comparison(
        nodes, edges, spec["updates"], spec["source"], label="sample-equal-ties"
    )
    print(format_report(sample_report))
    assert sample_report.parity_ok

    gn, ge, gu = grid_graph(rows=50, cols=50, seed=26111303, update_count=24)
    grid_report = run_comparison(gn, ge, gu, source=0, label="grid-50x50-localized")
    print("\n" + format_report(grid_report, max_rows=12))
    assert grid_report.parity_ok

    # 更大的网格看规模趋势。
    gn2, ge2, gu2 = grid_graph(rows=80, cols=80, seed=1303, update_count=20)
    big_report = run_comparison(gn2, ge2, gu2, source=0, label="grid-80x80-localized")
    print("\n" + format_report(big_report, max_rows=6))
    assert big_report.parity_ok

    out = {
        "sample": sample_report.summary(),
        "grid_50": grid_report.summary(),
        "grid_80": big_report.summary(),
    }
    reports_dir = Path(__file__).resolve().parent.parent / "reports"
    reports_dir.mkdir(exist_ok=True)
    out_path = reports_dir / "benchmark_report.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整对比报告已写入 {out_path}")
    return out


def demo_concurrency() -> Dict[str, Any]:
    _print_title("4. 缓存淘汰 × 查询取消：并发回收旧图安全演练")
    print("(a) 确定性竞态：查询阻塞在 Dijkstra 定稿点时，并发执行 LRU 淘汰与取消释放 ...")
    race = deterministic_evict_cancel_race(iterations=20)
    print(f"    竞态轮次={race['races']}  回收版本集合={race['reclaimed_versions']}  ok={race['ok']}")
    if race["errors"]:
        for err in race["errors"][:10]:
            print("    ERROR:", err)
    assert race["ok"], race["errors"]

    print("(b) 多线程压力：1 写线程持续更新 + 6 读线程并发查询/随机取消 + 小缓存淘汰 ...")
    stress = threaded_stress(
        rows=24, cols=24, writers=1, readers=6,
        updates_per_writer=30, queries_per_reader=15, cache_size=4,
    )
    print(
        f"    成功查询={stress['successes']}  取消={stress['cancelled']}  "
        f"当前版本=v{stress['current_version']}  回收旧版本数={stress['reclaimed_count']} "
        f"缓存淘汰={stress['cache_evictions']}  hits={stress['cache_hits']}  "
        f"misses={stress['cache_misses']}"
    )
    print(f"    结束后存活版本={stress['alive_versions']}（应只有当前版本）  reclaim_ok={stress['reclaim_ok']}")
    if stress["errors"]:
        for err in stress["errors"][:10]:
            print("    ERROR:", err)
    assert stress["ok"], stress["errors"]
    return {"race": race, "stress": stress}


def main() -> int:
    t0 = time.perf_counter()
    spec = load_sample()
    demo_samples_and_bounds(spec)
    isolation = demo_updates_and_isolation(spec)
    benchmark = demo_benchmarks(spec)
    concurrency = demo_concurrency()

    _print_title("演示结论")
    s = benchmark["sample"]["saving"]
    g = benchmark["grid_50"]["saving"]
    print(
        f"样例脚本 7 次更新：边扫描 增量 {benchmark['sample']['impact_total']['edge_scans']} "
        f"vs 整源 {benchmark['sample']['full_total']['edge_scans']} "
        f"（减少 {s['edge_scan_reduction_pct']}%，{s['edge_scan_speedup_x']}x），parity 全部一致。\n"
        f"50x50 网格 24 次局部更新：边扫描 增量 {benchmark['grid_50']['impact_total']['edge_scans']} "
        f"vs 整源 {benchmark['grid_50']['full_total']['edge_scans']} "
        f"（减少 {g['edge_scan_reduction_pct']}%，{g['edge_scan_speedup_x']}x）。\n"
        f"并发演练：确定性竞态 {concurrency['race']['races']} 轮全部安全回收；"
        f"压力测试成功 {concurrency['stress']['successes']} 次、取消 "
        f"{concurrency['stress']['cancelled']} 次，旧图全部回收，无遍历已删边。\n"
        f"端到端耗时 {time.perf_counter() - t0:.2f}s。"
    )
    print("\n全部演示检查通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
