"""增量路径引擎（pointwise-delivery）。

模块划分::

    model     领域类型、权重域校验、取消令牌、路径结果
    table     源距离表（SSSP 结果）、成本计数、最短路树工具
    snapshot  不可变图版本、快照注册与引用计数回收
    dijkstra  确定性（等长路径字典序决胜）整源 Dijkstra
    impact    按边追踪影响的增量推进（下降传播 / 增加时子树重算 / 借用）
    cache     有界 LRU 源距离缓存（持有快照租约）
    engine    PathEngine 门面：版本化更新、快照查询会话、取消
    oracle    小规模暴力枚举，用于校验等长路径与增量结果
    benchmark 按边追踪 vs 整源重算的成本对比
    stress    淘汰 × 取消并发回收压力演练
    demo      端到端样例与对比演示

设计要点见 README.md。
"""

from .model import (
    MAX_WEIGHT,
    MIN_WEIGHT,
    CancelToken,
    Edge,
    PathEngineError,
    PathResult,
    QueryCancelled,
    WeightValidationError,
    validate_weight,
)
from .snapshot import GraphClosedError, GraphSnapshot, SnapshotRegistry, SnapshotLease
from .table import CostCounters, SourceTable, tables_equal
from .dijkstra import dijkstra_sssp
from .impact import advance_source_table, ImpactOutcome
from .cache import DistanceCache
from .engine import PathEngine, QuerySession, UpdateReport
from .benchmark import BenchmarkReport, run_comparison, grid_graph, load_sample

__all__ = [
    "MAX_WEIGHT",
    "MIN_WEIGHT",
    "CancelToken",
    "Edge",
    "PathEngineError",
    "PathResult",
    "QueryCancelled",
    "WeightValidationError",
    "validate_weight",
    "GraphClosedError",
    "GraphSnapshot",
    "SnapshotRegistry",
    "SnapshotLease",
    "CostCounters",
    "SourceTable",
    "tables_equal",
    "dijkstra_sssp",
    "advance_source_table",
    "ImpactOutcome",
    "DistanceCache",
    "PathEngine",
    "QuerySession",
    "UpdateReport",
    "BenchmarkReport",
    "run_comparison",
    "grid_graph",
    "load_sample",
]

__version__ = "1.0.0"
