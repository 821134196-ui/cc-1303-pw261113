"""成本对比：按边追踪影响（增量） vs 整源重算（Dijkstra）。

对同一条更新脚本、同一张图、同一个源，逐版本执行：

* impact：以上一版本的增量表为输入，调用 :func:`advance_source_table`；
* full  ：在新版本上从源点完整运行确定性 Dijkstra。

每一步都断言两者的距离与规范路径完全一致（parity），并汇总统一口径的
工作计数（边扫描数 / 松弛数 / 定稿节点数 / 受影响子树大小 / 墙钟时间）。
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .dijkstra import dijkstra_sssp
from .impact import advance_source_table
from .model import MAX_WEIGHT, Edge, validate_weight
from .snapshot import GraphSnapshot
from .table import CostCounters, SourceTable, tables_equal

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "samples" / "sample_graph.json"


def load_sample(path: Optional[Path] = None) -> Dict[str, Any]:
    """读取内置样例 JSON（含等长路径与越界权重用例）。"""
    with open(path or SAMPLE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def sample_to_graph(spec: Dict[str, Any], *, weight_max: int = MAX_WEIGHT) -> Tuple[Tuple[Any, ...], Tuple[Edge, ...]]:
    nodes = tuple(spec["nodes"])
    edges = tuple(
        Edge(
            eid=e["eid"],
            u=e["u"],
            v=e["v"],
            weight=validate_weight(e["weight"], weight_max),
            active=bool(e.get("active", True)),
        )
        for e in spec["edges"]
    )
    return nodes, edges


def apply_update(
    snap: GraphSnapshot,
    update: Dict[str, Any],
    *,
    weight_max: int = MAX_WEIGHT,
) -> GraphSnapshot:
    """把一条更新脚本应用到快照，返回下一版本快照（不经过引擎/锁）。"""
    eid = update["eid"]
    old_edge = snap.get_edge(eid)
    weight = (
        validate_weight(update["weight"], weight_max)
        if "weight" in update
        else old_edge.weight
    )
    active = bool(update["active"]) if "active" in update else old_edge.active
    new_edge = old_edge.with_state(weight=weight, active=active)
    new_edges = tuple(new_edge if e.eid == eid else e for e in snap.all_edges())
    return GraphSnapshot(snap.version + 1, snap.nodes, new_edges)


def grid_graph(
    rows: int = 50,
    cols: int = 50,
    *,
    seed: int = 26111303,
    weight_lo: int = 1,
    weight_hi: int = 5,
    update_count: int = 24,
) -> Tuple[Tuple[int, ...], Tuple[Edge, ...], List[Dict[str, Any]]]:
    """生成有向网格图与一组局部化更新脚本。

    边只向右 / 向下，权值由确定性 LCG 产生（小权域会自然形成大量等代价
    路径）。更新集中在若干“街区”的边上，包含权值升降与可用性切换，
    用来观察按边追踪相对整源重算的成本优势与最坏情形。
    """
    rng = random.Random(seed)
    nodes = tuple(r * cols + c for r in range(rows) for c in range(cols))
    edges: List[Edge] = []
    eid = 0

    def add(u: int, v: int) -> None:
        nonlocal eid
        eid += 1
        edges.append(Edge(eid=f"g{eid:04d}", u=u, v=v, weight=rng.randint(weight_lo, weight_hi)))

    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                add(u, u + 1)
            if r + 1 < rows:
                add(u, u + cols)

    # 挑选更新边：围绕 3 个分散街区取边，保证影响区域局部但类型多样。
    edge_ids = [e.eid for e in edges]
    chosen: List[str] = []
    centers = [(rows // 5, cols // 5), (rows // 2, cols // 2), (rows - rows // 5, cols - cols // 5)]
    for cr, cc in centers:
        for _ in range(update_count // len(centers) + 2):
            r = min(rows - 1, max(0, cr + rng.randint(-2, 2)))
            c = min(cols - 1, max(0, cc + rng.randint(-2, 2)))
            u = r * cols + c
            candidates = [e.eid for e in edges if e.u == u]
            if candidates:
                chosen.append(rng.choice(candidates))
    chosen = chosen[:update_count]

    updates: List[Dict[str, Any]] = []
    for i, eid_ in enumerate(chosen):
        kind = i % 4
        if kind == 0:
            updates.append({"eid": eid_, "weight": rng.randint(weight_lo, weight_hi)})
        elif kind == 1:
            updates.append({"eid": eid_, "weight": rng.randint(weight_hi + 1, weight_hi + 6)})
        elif kind == 2:
            updates.append({"eid": eid_, "active": False})
        else:
            updates.append({"eid": eid_, "active": True, "weight": rng.randint(weight_lo, weight_hi)})
    return nodes, tuple(edges), updates


@dataclass
class StepRow:
    index: int
    eid: str
    kind: str
    old_eff: Optional[int]
    new_eff: Optional[int]
    impact: CostCounters
    full: CostCounters
    parity: bool

    def to_dict(self) -> dict:
        return {
            "step": self.index,
            "edge": self.eid,
            "kind": self.kind,
            "old_effective": self.old_eff,
            "new_effective": self.new_eff,
            "impact": self.impact.as_dict(),
            "full_recompute": self.full.as_dict(),
            "parity": self.parity,
        }


@dataclass
class BenchmarkReport:
    label: str
    source: Any
    steps: List[StepRow] = field(default_factory=list)
    initial: Optional[CostCounters] = None

    @property
    def parity_ok(self) -> bool:
        return all(row.parity for row in self.steps)

    def totals(self) -> Tuple[CostCounters, CostCounters]:
        ti, tf = CostCounters(), CostCounters()
        for row in self.steps:
            ti.add(row.impact)
            tf.add(row.full)
        return ti, tf

    def summary(self) -> Dict[str, Any]:
        ti, tf = self.totals()

        def ratio(a: int, b: int) -> Optional[float]:
            return round(b / a, 2) if a > 0 else None

        return {
            "label": self.label,
            "source": self.source,
            "steps": len(self.steps),
            "parity_all_match": self.parity_ok,
            "impact_total": ti.as_dict(),
            "full_total": tf.as_dict(),
            "saving": {
                "edge_scan_speedup_x": ratio(ti.edge_scans, tf.edge_scans),
                "relax_speedup_x": ratio(ti.relax_updates, tf.relax_updates),
                "time_speedup_x": ratio(ti.elapsed_ns, tf.elapsed_ns),
                "edge_scan_reduction_pct": round(
                    100.0 * (1 - ti.edge_scans / tf.edge_scans), 1
                )
                if tf.edge_scans
                else None,
            },
            "per_step": [r.to_dict() for r in self.steps],
        }


def run_comparison(
    nodes: Sequence[Any],
    edges: Sequence[Edge],
    updates: Sequence[Dict[str, Any]],
    source: Any,
    *,
    label: str = "comparison",
    weight_max: int = MAX_WEIGHT,
) -> BenchmarkReport:
    """逐版本跑增量 vs 整源重算并校验 parity，返回完整报告。"""
    snap0 = GraphSnapshot(0, nodes, edges)
    initial_c = CostCounters()
    initial_table = dijkstra_sssp(snap0, source, counters=initial_c)

    report = BenchmarkReport(label=label, source=source, initial=initial_c)
    impact_table: SourceTable = initial_table
    prev_snap = snap0

    for i, update in enumerate(updates, start=1):
        new_snap = apply_update(prev_snap, update, weight_max=weight_max)

        ci = CostCounters()
        outcome = advance_source_table(impact_table, prev_snap, new_snap, update["eid"], ci)

        cf = CostCounters()
        full_table = dijkstra_sssp(new_snap, source, counters=cf)

        parity = tables_equal(outcome.table, full_table)
        if not parity:  # 额外给出首个分歧点，便于诊断
            raise AssertionError(
                f"[{label}] 第 {i} 步更新 {update['eid']} 增量结果与整源重算不一致: "
                f"dist_impact={dict(outcome.table.dist)} dist_full={dict(full_table.dist)}"
            )

        report.steps.append(
            StepRow(
                index=i,
                eid=update["eid"],
                kind=outcome.kind,
                old_eff=outcome.old_effective,
                new_eff=outcome.new_effective,
                impact=ci,
                full=cf,
                parity=True,
            )
        )
        impact_table = outcome.table
        prev_snap = new_snap

    return report


def format_report(report: BenchmarkReport, *, max_rows: Optional[int] = None) -> str:
    """生成可读的文本对比表。"""
    s = report.summary()
    lines: List[str] = []
    lines.append(f"=== 成本对比: {report.label} (source={report.source}, steps={s['steps']}) ===")
    header = (
        f"{'step':>4} {'edge':<6} {'kind':<20} "
        f"{'impScan':>8} {'fullScan':>9} {'impUpd':>7} {'fullUpd':>8} {'subTree':>8} {'parity':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    rows = report.steps if max_rows is None else report.steps[:max_rows]
    for r in rows:
        lines.append(
            f"{r.index:>4} {str(r.eid):<6} {r.kind:<20} "
            f"{r.impact.edge_scans:>8} {r.full.edge_scans:>9} "
            f"{r.impact.relax_updates:>7} {r.full.relax_updates:>8} "
            f"{r.impact.subtree_size:>8} {str(r.parity):>7}"
        )
    if max_rows is not None and len(report.steps) > max_rows:
        lines.append(f"... 其余 {len(report.steps) - max_rows} 步省略")
    ti, tf = report.totals()
    sv = s["saving"]
    lines.append("-" * len(header))
    lines.append(
        f"合计  edge_scans  增量={ti.edge_scans}  整源={tf.edge_scans}  "
        f"减少={sv['edge_scan_reduction_pct']}%  扫描加速={sv['edge_scan_speedup_x']}x"
    )
    lines.append(
        f"合计  relax_upd   增量={ti.relax_updates}  整源={tf.relax_updates}  "
        f"更新加速={sv['relax_speedup_x']}x"
    )
    lines.append(
        f"合计  墙钟(ms)    增量={ti.elapsed_ns/1e6:.3f}  整源={tf.elapsed_ns/1e6:.3f}  "
        f"时间加速={sv['time_speedup_x']}x"
    )
    lines.append(f"parity 全部一致: {report.parity_ok}")
    return "\n".join(lines)
