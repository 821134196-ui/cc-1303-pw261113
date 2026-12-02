# 增量路径引擎（pointwise-delivery）

一个**可增量执行**的最短路径引擎：边权或边的可用状态在运行中更新时，
已有查询始终按其启动时锁定的图版本读取（MVCC 快照隔离），新查询可以
借用不受更新影响的距离结果；LRU 缓存淘汰与查询取消并发时，旧图版本通过
引用计数租约安全回收，**任何新结果都不可能走到已删除/已关闭的边上**。

纯 Python 标准库实现（Python ≥ 3.10，开发验证环境 3.11），无第三方依赖，
测试用 `unittest`。

```bash
# 端到端演示：样例决胜 + 7 步更新 + 成本对比 + 并发回收演练（约 1.3s）
python3 run_demo.py
# 或：python3 -m pathengine.demo

# 全部测试（39 个用例，含真实线程竞态）
python3 -m unittest discover -s tests -v
```

---

## 1. 需求与交付对照

| 需求 | 实现 | 验证 |
| --- | --- | --- |
| 边权 / 可用状态运行中更新 | `PathEngine.update_edge(eid, weight=..., active=...)`，每次有效变更产生单调新版本 | `tests/test_versioning_cache.py` |
| 已有查询按启动版本读取 | `QuerySession` 启动时 `pin` 不可变 `GraphSnapshot`，计算只读该快照；更新不改变旧快照 | `test_old_session_reads_start_version_after_all_updates`（7 次更新后旧会话仍得 v0 结果） |
| 新查询借用不受影响的距离结果 | 每源 `SourceTable` 随更新按边追踪推进；离树变更直接 `borrowed`（0 边扫描）；LRU 缓存按源命中 | `tests/test_incremental_parity.py`、`test_versioning_cache.py` |
| 淘汰与取消同时发生时回收旧图 | `SnapshotRegistry` 正引用计数 + `SnapshotLease`；缓存条目与在途查询各持一租约，归零且非当前版本才 `close()` | `tests/test_reclaim_concurrency.py`：20 轮屏障确定性竞态 + 多种子线程压力 |
| 不允许新结果走到已删边上 | 路径结果经 `_validate_result` 逐边校验（存在、活跃、首尾衔接、费用和一致）；快照关闭后遍历邻接抛 `GraphClosedError`；新查询只钉当前指针 | 并发压力中零 `GraphClosedError`，结束后仅当前版本存活 |
| 含等长路径与越界权重的样例 | `samples/sample_graph.json`：3 条费用均为 5 的 S→T 路径（含两条同跳数菱形）+ 6 个非法权重用例 | `tests/test_dijkstra_ties.py`、`tests/test_weights.py`、`tests/test_sample_dataset.py` |
| 按边追踪影响 vs 整源重算成本比较 | `pathengine/benchmark.py` 统一计数器逐步骤对比，每步强制 parity | demo 第 3 节、`reports/benchmark_report.json` |

---

## 2. 快速上手

```python
from pathengine import PathEngine, Edge, CancelToken

nodes = ["S", "A", "B", "T"]
edges = [
    Edge("e1", "S", "A", 1),
    Edge("e2", "A", "T", 1),
    Edge("e3", "S", "B", 2),
    Edge("e4", "B", "T", 2),
]

engine = PathEngine(nodes, edges, max_cached_sources=16)

# 普通点到点查询：返回确定性规范路径（等代价时按边 ID 序列字典序）
result = engine.query("S", "T")
print(result.cost, result.edges)        # 2 ('e1', 'e2')

# 运行时更新：e2 升权，引擎增量推进所有已缓存源并发布新版本
report = engine.update_edge("e2", weight=5)
print(report.version, report.outcomes[0].kind)   # 1 increase-subtree

# 旧会话固定在启动版本，不受后续更新影响
with engine.begin_session("S") as old_session:
    engine.update_edge("e1", weight=9)          # v2
    old = old_session.path("T")                 # 仍是 v0：cost=2, ('e1','e2')

# 新查询读当前版本 v2：S->B->T = 4
new = engine.query("S", "T")
print(new.version, new.cost, new.edges)          # 2 4 ('e3','e4')

# 协作式取消
token = CancelToken()
# 另一个线程里 token.cancel()；Dijkstra 在弹出/定稿检查点抛 QueryCancelled
engine.query("S", "T", token=token)

engine.close()
```

也可以直接使用底层组件：`dijkstra_sssp(snapshot, source)` 得到
`SourceTable`；`advance_source_table(old_table, old_snap, new_snap, eid)`
把单源表推进一个版本，返回 `ImpactOutcome(kind, table, counters, ...)`。

---

## 3. 架构与核心机制

```
pathengine/
├── model.py          Edge / PathResult / CancelToken / 权重域校验 / 异常
├── table.py          SourceTable（dist/paths/pred_edge/树孩子）、CostCounters、parity
├── snapshot.py       GraphSnapshot（不可变 + 排序邻接）、SnapshotRegistry、SnapshotLease
├── dijkstra.py       确定性 Dijkstra：heap 标签 (cost, 边ID序列, 节点)
├── impact.py         按边影响追踪三策略（borrowed / decrease / increase-subtree）
├── cache.py          DistanceCache：按源 LRU，条目持有快照租约
├── engine.py         PathEngine 门面、QuerySession、更新串行化与发布闸门
├── oracle.py         暴力枚举简单路径（小图 parity  oracle）
├── benchmark.py     样例/网格图、更新脚本、run_comparison、文本报告
├── stress.py        淘汰×取消确定性竞态 + 多线程读写压力
└── demo.py           端到端演示
samples/sample_graph.json   等长路径 + 越界权重 + 7 步更新脚本
tests/                      39 个 unittest 用例 + 随机图工厂
reports/benchmark_report.json  demo 生成的量化对比报告
```

### 3.1 版本快照与 MVCC 隔离

- 每次**有效**更新构造全新 `GraphSnapshot(version, nodes, edges)`，版本号单调
  递增、失败也不复用；快照内邻接表/反向邻接表在构建时按
  `(str(eid), str(目标节点))` 排序为元组，保证遍历与决胜的确定性。
- 邻接表只含**活跃边**；`all_edges()` 保留含停用边的完整目录。
- `QuerySession` 启动时在提交锁内读取当前指针并 `registry.pin_snapshot()`
  取得 `SnapshotLease`；之后整个计算只引用该不可变快照。更新线程切换当前
  指针不会改动旧快照，因此旧查询天然读到“启动版本”。
- 非法权重（负数、越界、小数、字符串、布尔、NaN/Inf）在创建新版本**之前**
  被 `validate_weight` 拒绝，`update_edge` 抛 `WeightValidationError` 且版本
  号不变。

### 3.2 引用计数租约与旧图回收

`SnapshotRegistry` 维护 `version -> 快照` 与**正引用计数**：

- 引用来源有两类：每个在途 `QuerySession` 一个租约；每个 `CacheEntry` 经
  `DistanceCache.put` 为其表绑定的快照钉一个租约。
- `SnapshotLease.release()` 幂等、线程安全；引用归零且该版本**不是当前版本
  标记**时，注册器在同一把锁内把快照摘除并调用 `GraphSnapshot.close()`
  清空邻接表与边目录，记入 `reclaimed`。
- 当前版本即使引用归零也受保护（引擎强持有当前指针）。

锁顺序（无反向获取，故无死锁）：

```
_update_lock（更新串行）
  └─ _commit_lock（当前指针/版本标记、会话启动钉取）
       └─ registry 锁（引用计数/回收判定，原子）
            └─ cache 锁（LRU 结构；put 内 pin/release 走 registry 锁）
发布路径：_publish_lock（更新“推进全部缓存源 + 提交当前” 与 查询回填互斥）
  └─ _commit_lock
```

查询算完后回填缓存走 `PathEngine.publish_table`：在发布闸门 + 提交锁内
重新确认会话版本仍是当前版本，否则放弃回填——杜绝旧版本表覆盖更新推进的
新表（TOCTOU）。

### 3.3 “淘汰 × 取消”并发的安全论证

危险交错是：旧版本 v1 同时被缓存条目和一个阻塞中的查询持有（refcount=2）；
缓存淘汰线程释放缓存租约，查询线程被取消后在 `finally` 释放会话租约。

- 两次释放都进入注册器同一把锁做计数递减与回收判定：**只有最后一个释放
  使计数归零的线程**会执行 `close()` 并摘除快照，回收决策对引用计数原子。
- 因此只要查询还在运行（持有租约），旧图就不会被关闭，Dijkstra 遍历
  `outgoing/incoming` 不会遇到 `GraphClosedError`；若快照已关闭，访问会
  显式抛错而不是返回脏数据。
- 新查询只能经 `begin_session` 钉住 `engine._current`，而当前版本永远在
  注册器中且受当前标记保护，不可能拿到已回收版本。
- 每条返回的 `PathResult` 还要过 `_validate_result`：逐边确认
  `snapshot.get_edge(eid)` 存在且 `active`、端点首尾相接、权值和等于报告
  `cost`。这是“新结果不走已删边”的最后一道断言。

`stress.deterministic_evict_cancel_race` 用 `Barrier(2)` 让淘汰与取消释放
精确并发，并在 Dijkstra 定稿钩子里阻塞以保证两个租约同时存在；
`threaded_stress` 则用 1 写 + 多读 + 随机 `Timer` 取消 + 小缓存持续淘汰做
长时压测，静默期断言 `alive_versions == (current,)` 且
`0..current-1` 全部进入回收记录。

### 3.4 确定性等长路径决胜

Dijkstra 堆标签为 `(total_cost, edge_id_tuple, node)`，松弛比较使用
`(新距离, 新边ID序列) < (旧距离, 旧路径键)`；过期条目要求距离与路径键
**精确匹配**才跳过。于是任意等代价路径之间按边 ID 序列字典序唯一决胜，
且与边的插入顺序无关（有测试专门反转边顺序比对）。权重允许 `0`。

### 3.5 按边追踪影响的三种增量策略

对两个相邻版本间唯一变化的边 `e=(u,v)`，对每个已缓存源的规范表：

1. **`borrowed`（借用）**：有效权值未变；或变更为升权/停用且 `e` 不是
   该源规范最短路树中头部 `v` 的入树边（`pred_edge[v] != eid`）。
   规范路径不经过 e，旧距离与规范路径全部有效，复制表壳、零边扫描。
   （降权后若新标签无法改进头部，传播零更新，也归为 borrowed。）
2. **`decrease-propagation`（下降传播）**：权值下降或边启用。以
   `dist[u] + new_weight` 为头部 `v` 播种改进标签，仅把标签真正改进的
   节点入堆、仅扫描这些节点的出边；未受影响节点的旧标签作为可行上界。
3. **`increase-subtree`（子树重算）**：升权/停用且 e 是树边
   `pred_edge[v] = eid`。旧规范路径使用 e 的节点恰好是 `v` 的最短路树
   子树；清空子树标签，扫描子树各节点的新图**反向邻接**寻找“干净节点 →
   子树”的边界边作为种子，在子树内跑字典序受限 Dijkstra；子树外标签
   定稿不变。

每个策略产出与全新 `dijkstra_sssp` 逐字典相等的 `SourceTable`
（`tables_equal` 比较 dist/paths/pred_edge）。计数器统一口径：
`edge_scans`（邻接考察次数，子树策略含边界入边考察）、`relax_attempts`、
`relax_updates`、`settled`、`seeds`、`subtree_size`、`borrowed`、
`elapsed_ns`，增量与整源使用同一组字段以便对比。

---

## 4. 样例数据集

`samples/sample_graph.json`（节点 `S,A,B,C,D,T`，10 条边，`weight_max=1e9`）。

**三条初始等长（cost=5）S→T 路径：**

| 路径 | 边序列 | 跳数 | 说明 |
| --- | --- | --- | --- |
| 规范选择 | `e01(S→A,w2) + e02(A→T,w3)` | 2 | 与 e03-e04 同跳数等长，边 ID 字典序最小 |
| 备选 | `e03(S→B,w2) + e04(B→T,w3)` | 2 | 同跳数等长菱形 |
| 备选 | `e05(S→C,w1)+e06(C→D,w1)+e07(D→T,w3)` | 3 | 三跳等权 |

另有 `e08 A→C w1`、`e09 B→D w1`、`e10 C→T w6` 构成绕路。

**6 个必须拒绝的越界/非法权重**（`validate_weight` 的错误码）：

| 用例 | 输入 | code |
| --- | --- | --- |
| negative | `-5` | `negative` |
| above_max | `9_999_999_999`（> 1e9） | `out_of_range` |
| fractional | `1.5` | `non_integer` |
| string | `"heavy"` | `type` |
| boolean | `true` | `bool`（bool 是 int 子类，必须显式拒绝） |
| overflow_float | `1e999`（解析为 Inf） | `nan_inf` |

**7 步更新脚本**（每步都有中文 `scene`，策略序列已被测试固化）：

| 步 | 更新 | 增量策略 | 效果 |
| --- | --- | --- | --- |
| v1 | `e02` 3→4 | increase-subtree（子树={T}） | T 改走 e03-e04，仍 cost 5 |
| v2 | `e04` 3→4 | increase-subtree | T 改走 e05-e06-e07，cost 5 |
| v3 | `e07` 3→2 | decrease-propagation（1 扫描） | T 降到 4 |
| v4 | `e01` 停用 | increase-subtree（子树={A}，无边界种子） | A 不可达，其余表不变 |
| v5 | `e01` 恢复且 w=1 | decrease-propagation（3 扫描） | A 以 cost 1 恢复 |
| v6 | `e10` 6→9 | **borrowed（0 扫描）** | e10 是离树边，整张表借用 |
| v7 | `e10` 9→1 | decrease-propagation（1 扫描） | T 经 e05-e10 降到 **cost 2** |

---

## 5. 成本对比结果

`python3 run_demo.py` 第 3 节对三个场景逐步骤运行
`advance_source_table` 与全新 `dijkstra_sssp`，每步断言 parity。
以下为本次实测（同机、Python 3.11；墙钟受调度影响，**边扫描/松弛计数
是主指标**，墙钟仅作参考）：

| 场景 | 更新步数 | 增量 edge_scans | 整源 edge_scans | 扫描减少 | 扫描加速 | 松弛更新 增量/整源 | 墙钟 增量/整源 | 时间加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 样例（10 边小图，含等长/停用） | 7 | **13** | **67** | 80.6% | **5.15×** | 7 / 45（6.43×） | 0.076 / 0.045 ms | 0.58×* |
| 50×50 网格（2450 节点 / 4900 边，24 次局部更新） | 24 | **509** | **117,533** | 99.6% | **230.91×** | 193 / 70,621（365.9×） | 28.1 / 105.2 ms | **3.75×** |
| 80×80 网格（6400 节点 / 12640 边，20 次局部更新） | 20 | **5,375** | **252,750** | 97.9% | **47.02×** | 2,986 / 150,753（50.5×） | 65.2 / 275.4 ms | **4.22×** |

\* 样例图只有 10 条边，增量侧的函数/数据结构固定开销与整源 Dijkstra 的
极短耗时同量级，墙钟比不具参考意义；此时计数口径显示的 5.15× 扫描削减
才是稳定结论。网格规模增大后，局部更新的影响区域占比极小，增量优势
急剧放大。

**诚实的最坏情形**：若一次“降权”使改进传播覆盖图的大部分节点（例如
80×80 第 5 步一次降权触发 4653 次扫描、2651 次更新），增量成本会接近
整源重算——但仍逐标签 parity，且不会超过“考察受影响节点出边 + 边界
考察”的量级；而离树更新（网格脚本中大量 `borrowed` 步）成本恒为 0 次
边扫描。成本对比的完整逐步骤数据在
`reports/benchmark_report.json`（含每个场景的 `per_step` 计数与
`parity_all_match`）。

也可以在自己的图上调用：

```python
from pathengine import run_comparison
report = run_comparison(nodes, edges, updates, source="S", label="my-graph")
print(report.parity_ok)
print(report.summary()["saving"])
from pathengine.benchmark import format_report
print(format_report(report))
```

---

## 6. 测试与验证

```bash
python3 -m unittest discover -s tests -v
```

39 个用例分布：

- `test_weights.py`：权重域边界与 13 类非法值错误码；样例 6 个越界用例；
  引擎拒绝坏更新且不产生新版本。
- `test_dijkstra_ties.py`：样例三条等长路径与 oracle 枚举一致；菱形字典序
  决胜；边顺序无关；零权边；120 个随机小图对暴力简单路径 oracle 的距离与
  规范路径完全一致；预取消/定稿钩子取消抛 `QueryCancelled`。
- `test_incremental_parity.py`：60 组随机图 × 最多 14 步随机更新的单源
  序列 parity（三策略均被真实触发）；30 组等长边密集图；树边升降/停用/
  恢复往返；离树升权零扫描借用等定向场景。
- `test_versioning_cache.py`：7 次更新后旧会话仍读 v0；新旧会话并发看到
  不同版本；no-op 不升版本；缓存命中；`max_cached_sources=2` 的 LRU
  淘汰与重算；预取消与计算中取消释放租约；注册器引用计数/当前保护/
  重复注册/回收后 pin 报错。
- `test_reclaim_concurrency.py`：20 轮屏障确定性淘汰×取消竞态；16×16 与
  3 个种子的线程压力（写/读/随机取消/小缓存），断言终态仅当前版本存活、
  所有旧版本有回收记录、零异常。
- `test_sample_dataset.py`：样例三条等长路径集合；6 个错误码；7 步策略
  序列精确匹配预期且 parity；终点叙事 v7=`e05-e10` cost 2；30×30 网格
  对比扫描削减 >50%；`reports/benchmark_report.json` 产物校验。

此外在开发中跑过**超出套件规模**的验证（均可复现）：

- 400 组随机图、共约 6,500 个增量步骤（borrowed 4732 / subtree 1175 /
  decrease 564），每步与全新 Dijkstra 逐表相等；
- 60 个引擎级多源缓存试验（每试验 4 个源、15 次更新），每次更新后缓存
  中所有源表与当前快照整源 Dijkstra 相等；
- 150 次确定性竞态零错误；13 个种子（28×28 网格、6 读线程、约 30 次
  更新/12 次查询每读者）压力全部 `ok`，含数十次缓存淘汰与取消，终态
  回收不变量全部成立。

---

## 7. 设计边界与扩展说明

- 更新粒度为**单条边**一次有效状态变更；批量更新可逐条调用（每条产生一个
  版本并推进缓存），或在 `impact` 层按多边差异扩展（当前三策略的正确性
  证明与测试均以单步差异为前提）。
- 图规模与权重为 Python `int`（权重域默认 `[0, 1_000_000_000]`，可在
  `PathEngine(weight_max=...)` 调整；拒绝负数与非整数）。
- 缓存为进程内、按源 LRU；表对象发布后不可变，可在锁外安全共享。
- 取消是协作式的（检查点在 Dijkstra 出堆与每个节点定稿后）；阻塞在用户
  `on_settle` 回调中的查询需要回调自身响应 `CancelToken`（竞态演练中即
  用事件钩子精确控制阻塞点）。
- 并发模型针对单进程多线程；快照与租约协议不依赖 GIL 之外的机制，注册器
  锁保证引用计数原子性。

## 8. 运行环境

- Python 3.10+（仅标准库；开发与验证使用 Python 3.11.2 / Linux）。
- 无需安装任何依赖、无需网络。
