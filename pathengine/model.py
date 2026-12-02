"""领域模型：边、权重域、取消令牌、路径结果与异常。

权重域（“越界权重”的判定标准）
------------------------------
引擎只接受**非负整数**边权，且不超过 ``max_weight``（默认 1_000_000_000）。
以下输入一律拒绝并抛出 :class:`WeightValidationError`：

* 负数（Dijkstra 标签设定法要求非负权）；
* 超过上界的整数 / 溢出浮点（越界）；
* 非整数浮点（如 1.5）、NaN、±Inf；
* 字符串等非数值类型；
* 布尔值（``bool`` 是 ``int`` 子类，但语义上不是权重）。

拒绝发生在写入新版本之前，因此非法更新不会产生任何图版本，
也不可能污染缓存或被查询读到。
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Hashable, Optional, Sequence, Tuple

NodeId = Hashable
EdgeId = Hashable

#: 合法边权下界（含）。
MIN_WEIGHT: int = 0
#: 合法边权上界（含）。样例中的 9_999_999_999 即越界权重。
MAX_WEIGHT: int = 1_000_000_000


class PathEngineError(Exception):
    """路径引擎所有领域异常的基类。"""


class WeightValidationError(PathEngineError, ValueError):
    """权重不在允许域内。

    ``code`` 取值：``bool`` / ``type`` / ``nan_inf`` / ``non_integer`` /
    ``negative`` / ``out_of_range``。
    """

    def __init__(self, value: Any, reason: str, code: str):
        self.value = value
        self.reason = reason
        self.code = code
        super().__init__(f"非法权重 {value!r}: {reason} ({code})")


class QueryCancelled(PathEngineError):
    """查询在协作检查点收到取消信号。"""


def validate_weight(value: Any, max_weight: int = MAX_WEIGHT) -> int:
    """把原始权重校验并规范化为非负整数。

    :raises WeightValidationError: 任何越界 / 非法输入。
    """
    if isinstance(value, bool):
        raise WeightValidationError(value, "布尔值不能作为权重", "bool")
    if isinstance(value, int):
        weight = value
    elif isinstance(value, float):
        if math.isnan(value):
            raise WeightValidationError(value, "权重不能是 NaN", "nan_inf")
        if math.isinf(value):
            raise WeightValidationError(value, "权重不能是无穷大", "nan_inf")
        if not value.is_integer():
            raise WeightValidationError(value, "权重必须是整数", "non_integer")
        weight = int(value)
    else:
        raise WeightValidationError(value, f"权重必须是整数，得到 {type(value).__name__}", "type")

    if weight < MIN_WEIGHT:
        raise WeightValidationError(value, f"权重不能为负（下界 {MIN_WEIGHT}）", "negative")
    if weight > max_weight:
        raise WeightValidationError(
            value, f"权重 {weight} 超过上界 {max_weight}", "out_of_range"
        )
    return weight


@dataclass(frozen=True)
class Edge:
    """一条有向边的目录记录。

    边的存在性（eid/u/v）在图的生命周期内固定；运行时只更新
    ``weight`` 与 ``active``（可用状态）。``active=False`` 表示该边
    在当前版本被删除 / 禁用，等效权值为无穷大。
    """

    eid: EdgeId
    u: NodeId
    v: NodeId
    weight: int
    active: bool = True

    @property
    def effective_weight(self) -> Optional[int]:
        """当前版本下的有效权值；不可用边返回 ``None``（即 ∞）。"""
        return self.weight if self.active else None

    def with_state(self, *, weight: Optional[int] = None, active: Optional[bool] = None) -> "Edge":
        return Edge(
            eid=self.eid,
            u=self.u,
            v=self.v,
            weight=self.weight if weight is None else weight,
            active=self.active if active is None else active,
        )


@dataclass(frozen=True)
class PathResult:
    """一次点到点查询的结果（不可变）。

    决胜规则固定为 ``(总权值, 边 ID 序列字典序)``，因此等长（等权且
    通常同跳数）路径之间有唯一、跨更新可复现的选择；增量与整源重算
    必须给出完全相同的结果。
    """

    source: NodeId
    target: NodeId
    version: int
    cost: Optional[int]
    edges: Tuple[EdgeId, ...] = ()
    nodes: Tuple[NodeId, ...] = ()
    tie_break: str = "cost-then-lexicographic-edge-id"
    cancelled: bool = False

    @property
    def reachable(self) -> bool:
        return self.cost is not None

    def describe(self) -> str:
        if self.cost is None:
            return f"v{self.version} {self.source} -> {self.target}: 不可达"
        chain = " -> ".join(str(n) for n in self.nodes)
        return (
            f"v{self.version} {self.source} -> {self.target}: cost={self.cost} "
            f"hops={len(self.edges)} edges={list(self.edges)} | {chain}"
        )


class CancelToken:
    """协作式取消令牌（线程安全）。

    查询引擎在 Dijkstra 每个定稿节点处检查 :meth:`raise_if_cancelled`；
    取消只设置事件，真正的释放发生在查询线程的 ``finally`` 中，
    因此不会出现“查询还在遍历就被另一线程拆掉旧图”的情况。
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise QueryCancelled("查询已被取消")

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._event.wait(timeout)
