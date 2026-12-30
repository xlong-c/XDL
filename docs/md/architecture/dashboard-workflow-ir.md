# Dashboard Workflow IR 契约 (WorkflowSnapshot v1)

本文是 dashboard 工作流系统的跨语言契约事实源, 覆盖前端, Go dashboard, Python compiler 和 XDL 执行层. 修改节点目录, 快照字段, 错误码或 API 形状时, 先改本文与 `xdl/workflow/node_catalog.json`, 再改实现.

对应规划文档: [../../plans/2026-11-18-dashboard-arbitrary-dag-plan.md](../../plans/2026-11-18-dashboard-arbitrary-dag-plan.md).

## 目标与非目标

以下图契约用于已有工作流. 项目训练脚本独立使用 `POST /api/scripts/inspect` 与 `POST /api/scripts/run`, 共享项目作用域, 队列和监控. 查看只解析源码. 运行仅允许服务端可信目录中的项目入口, 请求传相对路径, 摘要与有限的参数覆盖, 服务端重新读取和校验. 脚本的控制流和手动优化保留在 Python 中, 避免转换为图时丢失分支与回调语义.

**目标:** 让 dashboard 的画布成为一个真实的一等对象: 有类型, 有版本, 可持久化, 可校验, 可编译, 可复现, 并且节点图的修改确实改变训练配置.

**非目标:**

- 不允许浏览器提交 Python 源码, import 路径或任意可执行字符串. 节点的 `target` 必须命中节点目录.
- 不在 Go 中复制 XDL registry, 组件构建逻辑或端口语义.
- 不改变 `xdl/config/schema.py` 与 `xdl/config/setup.py` 的稳定使用方式.

## 三层边界

| 层 | 负责 | 明确不负责 |
| --- | --- | --- |
| Preact 前端 | 编辑图, 渲染端口与参数表单, 本地结构提示, 保存草稿, 调用预检与排队 | 生成最终 YAML, 判断 target 是否真实存在 |
| Go dashboard | JSON envelope, 结构校验, 规模限制, 快照持久化与不可变 run 关联, 队列与 GPU 互斥, SSE, 转发节点目录 | 组件目录语义, 参数语义, 端口类型语义, XDL 组件构建 |
| Python compiler | 节点目录语义, 端口类型检查, target 与参数校验, 图可达性, schema-v1 lowering, dag-runtime manifest | 队列, 进程生命周期, GPU 资源 |
| XDL | `setup_from_yaml()` 稳定入口, `TrainSetup`, `Trainer` 生命周期, `xdl.workflow.executor` 的 dag-runtime 执行 | dashboard 的 HTTP 与持久化 |

Go 只从节点目录文件读取 `limits` 一个键, 其余字段原样转发给前端. 这是唯一一处 Go 读取目录内容的地方, 目的是让快照规模上限只有一份数字.

## WorkflowSnapshot v1

快照是不可变 JSON 对象. 权威结构模型在 `xdl/workflow/ir.py` 的 `WorkflowSnapshot`, 下面是等价 JSON 形状:

```json
{
  "version": 1,
  "id": "wf-7f3c1d2e",
  "name": "CIFAR-10 VGG-11 标准训练图",
  "execution_profile": "schema-v1",
  "nodes": [
    {
      "id": "model",
      "kind": "model",
      "target": "registry:vgg11_bn",
      "params": {"num_classes": 10, "dropout": 0.2},
      "position": {"x": 40, "y": 200},
      "metadata": {"label": "VGG-11 BN"}
    }
  ],
  "edges": [
    {
      "id": "e-model",
      "from": {"node": "model", "port": "module"},
      "to": {"node": "trainer", "port": "model"}
    }
  ],
  "settings": {"launcher": "none", "devices": [], "runtime": {"seed": 42}}
}
```

字段规则:

| 字段 | 规则 |
| --- | --- |
| `version` | 必须显式存在且等于 `1`. 缺失或未知版本一律拒绝, 不做兼容猜测. |
| `id` | 服务端创建快照时生成; 客户端提交时可以省略. |
| `name` | 非空字符串, 长度不超过 `limits.max_name_length`. |
| `execution_profile` | 必须显式声明, 取值 `schema-v1` 或 `dag-runtime`. 缺失即拒绝. |
| `nodes` | 非空数组, 数量不超过 `limits.max_nodes`. |
| `nodes[].id` | 非空字符串, 图内唯一, 长度不超过 `limits.max_id_length`. |
| `nodes[].kind` | 必须命中节点目录的 `kind`. |
| `nodes[].target` | 必须是该 `kind` 在目录中声明的 `target` 之一. |
| `nodes[].params` | JSON 对象, 只允许目录为该 target 声明的参数名; 深度与字节数受限. |
| `node_graph_version` | 可省略时表示 legacy v1 节点形状. 值为 `2` 时, 顶层图和 `step_graph` 的所有节点都必须使用 atomic 节点形状. |
| `nodes[].position` | UI 元数据, 不参与训练语义, 但参与快照哈希. |
| `nodes[].metadata` | UI 元数据 (显示名等), 不参与训练语义, 但参与快照哈希. |
| `edges` | 数组, 数量不超过 `limits.max_edges`; 只引用已存在节点与已声明端口. |
| `edges[].id` | 非空字符串, 图内唯一; 省略时由服务端按索引生成 `edge-<n>`. |
| `edges[].from` / `to` | `{"node": <节点 id>, "port": <端口名>}`. 不允许自环, 不允许重复连线. 一个输入端口只允许一个来源, 除非目录把它声明为 `multi` (例如 `trainer.loss`). |
| `settings` | JSON 对象. `settings.runtime` 只允许 `seed`; `launcher` 与 `devices` 是排队默认值, run 请求可以覆盖. |
| `step_graph` | 可省略. 只支持 `dag-runtime`. 由独立的 `nodes` 和 `edges` 组成, 使用相同的结构限制及独立的 ID 命名空间, 并参与快照哈希. 子图节点取自目录的 `step_kinds`. |

`inputs: string[]` 这种旧表达不再被接受: 连接关系只能通过 `edges` 表达, 端口名必须来自节点目录.

### Atomic 节点形状 (node_graph_version 2)

v2 节点把节点类型, 实现选择和字段来源分开声明. 一个节点的形状如下:

```json
{
  "id": "model",
  "type": "model.construct",
  "version": 1,
  "implementation": {"kind": "registered_component", "target": "registry:simple_mlp"},
  "fields": {"hidden": {"source": "literal", "value": 32}},
  "mode": "active",
  "position": {"x": 40, "y": 200}
}
```

`type` 必须命中目录的 `atomic_types`; `version` 必须等于该类型声明的版本; `implementation.kind` 与 target 必须由该类型及传统节点目录共同允许. 当前仅接受 `literal` 字段来源和 `active` mode. 未知字段, 非 literal 来源, disabled/bypassed mode 和未显式声明的 implementation 会在预检时拒绝. literal 字段在 Python lowering 时显式转换为传统节点参数; Go 只校验 atomic 节点结构, 不复制 lowering 映射.

`node_graph_version: 2` 作用于快照内的顶层图和训练步图, 不允许在同一快照中混用 legacy 与 atomic 节点. legacy 快照省略该字段并继续使用 `kind`, `target`, `params`. `xdl/workflow/node_catalog.json` 的 `atomic_types` 是 atomic type 到 legacy runtime kind 的映射及其结构约束来源.

### 端口类型

端口类型是封闭集合, 定义在节点目录的 `port_types`:

装配层使用 `dataset`, `transform`, `collate`, `loader`, `model`, `loss`, `optimizer`, `scheduler`, `metric`, `run`, `checkpoint`, `any`. 训练步层使用 `batch`, `tensor`, `scalar`, `metric_value`.

普通端口必须同类型. 装配层的 `any` 用于泛型节点; `identity` 与 `compose` 的输出类型根据上游确定, 不会把已知类型放宽为 `any`. 类型不一致报 `type_mismatch`.

### 节点目录

唯一实体来源是 `xdl/workflow/node_catalog.json`, 由 `xdl.workflow.load_catalog()` 读取, 通过 `GET /api/workflows/catalog` 原样转发给前端. 目录包含:

- `limits`: 快照规模上限 (Go 与 Python 共用).
- `profiles`: 执行 profile 说明.
- `port_types`: 端口类型说明.
- `kinds[]`: 每种节点的 `label`, `group`, `summary`, `profiles`, `inputs`, `outputs`, `targets`.
- `kinds[].targets[].params[]`: 参数名, 类型, 是否必需, 默认值, 取值范围, 枚举选项.

参数类型封闭集合: `integer`, `number`, `boolean`, `string`, `enum`, `list_integer`, `list_number`, `data_path`.

`data_path` 必须是相对路径, 不允许绝对路径和 `..`, 由 dashboard 解析到配置的 `data_root`. CIFAR-10/100 设置 `download: false` 时, 预检使用 torchvision 的目录布局和校验和检查训练文件, 测试文件与元数据. 校验通过后才显示样本预览.

端口声明里的 `multi: true` 表示该输入端口可以同时接入多个上游, 例如 `trainer.loss` 和 `StepOutput.metrics`. 其余输入端口只允许一个来源.

`target` 使用 `source:name` 格式:

- `registry:<name>`: XDL registry 名称, 例如 `registry:vgg11_bn`.
- `<module>:<attr>`: 可导入模块属性, 例如 `torch.optim:SGD`.
- `builtin:<name>`: dashboard 与 workflow runtime 内建节点, 例如 `builtin:Trainer`. `builtin` 不是 registry, 不能出现在用户自建的 registry 组件里.

### 组件选择器与 Python 签名

`GET /api/workflows/components` 使用与语义预检相同的 Python 解释器,项目目录和 `workflow_catalog`.Go 调用 Python CLI 的 `describe_components` 动作,返回 `{"components": [...]}`.每项以 `kind` 和 `target` 标识,提供 `source` (`builtin`,`registry`,`module`) 和 `available`.可读取签名的非内建组件附带 `parameters`,列出参数名,Python 参数类别,是否必需,可读注解和可安全序列化的标量默认值.

目录声明决定可选 target,可写配置字段,默认配置和图端口.服务端只查询配置目录列出的 target.组件解析复用语义预检的解析入口,签名读取使用 `inspect.signature`,无需实例化组件.例如,ResNet18 的 `num_classes` 属于构造签名,`module` 属于模型节点的输出端口.签名信息只用于显示,快照,端口和连线继续按目录契约处理.

单个组件解析失败会标记为不可用.解析成功但无法读取签名时,仍可使用该组件的目录字段.接口级失败返回 `503 components_unavailable`,编辑器仍可使用目录.Go 在进程内缓存查询成功的结果,整体失败可在 10 秒后重试.部署更新目录或 Python 组件后,重启 Dashboard 即可重新加载.

新入队的 workflow manifest 携带服务端配置的 `workflow_catalog_path`.Worker 用它读取快照,编译并执行 DAG.较早的 manifest 缺少该字段时沿用包内目录.

### 标准训练图

标准 `schema-v1` 图必须包含且只包含一个 `trainer` 节点, 一个 `model` 节点, 一个 `optimizer` 节点, 至少一个 `loss` 节点, 至少一个接到 `trainer.train_loader` 的 `dataloader`. 可选 `val_loader`, `scheduler`, `checkpoint`, 多个 `metric` 和多个不同 target 的 `callback`.

共享测试快照包括 [CIFAR-10 标准图](<../../../dashboard/templates/workflows/cifar10-demo.json>), [CPU 冒烟图](<../../../dashboard/templates/workflows/synthetic-cpu-demo.json>), [分支合并图](<../../../dashboard/templates/workflows/dag-runtime-demo.json>), [CPU 双层训练图](<../../../dashboard/templates/workflows/step-graph-cpu-demo.json>) 和 [atomic v2 CPU 训练图](<../../../dashboard/templates/workflows/atomic-nodes-cpu-demo.json>).

### schema-v1 lowering 规则

| 节点 | 落点 |
| --- | --- |
| `transform` 链 (按端口串联) | `train_transforms` / `val_transforms`, 生成 `Compose(transforms=[...])` |
| `dataset` | `train_dataset` / `val_dataset`, `params.transform: ${train_transforms}` |
| `dataloader` | `train_dataloader` / `val_dataloader`, `dataset: ${train_dataset}`, `params` 来自节点参数 |
| `model` | `model: {target, params}` |
| `loss` (可多个) | `loss: [{target, params, weight}]` |
| `optimizer` | `optimization.optimizer: {target, params}` |
| `scheduler` | `optimization.scheduler: {target, params}` |
| `metric` (可多个) | `metrics: [{target, params}]` |
| `trainer` | `trainer: {max_epochs, batch_size, gradient_accumulation_steps, grad_clip_max_norm, precision}` |
| `callback` (可多个) | `callbacks: [{target, params}]`, 按节点 ID 升序 |
| `checkpoint` | `checkpoint: {save_last, save_top_k, monitor, mode, every_n_epochs}` |
| `settings.runtime.seed` | `runtime.seed` |

`train` / `val` 的归属完全由 `trainer` 节点的 `train_loader` / `val_loader` 输入端口反推, 不靠节点顺序或命名猜测. 无法反推到 `train_loader` 的 dataset 分支报 `unreachable_node`.

### 执行 profile

| profile | 支持图 | 执行入口 |
| --- | --- | --- |
| `schema-v1` | 目录中 `profiles` 含 `schema-v1` 的节点, 且能按上表 lowering | 生成 YAML -> `setup_from_yaml()` -> `Trainer` |
| `dag-runtime` | 目录中 `profiles` 含 `dag-runtime` 的节点, 含分支, 多输入, 合并 | `xdl.workflow.executor` 构建 `TrainSetup` -> `Trainer.from_setup()` |

`identity`, `compose`, `merge`, `sink`, `dataset_split` 和 `collate` 只支持 `dag-runtime`. 图里出现这些节点但 `execution_profile` 是 `schema-v1` 时报 `unsupported_profile`.

### 装配节点的载荷

- `dataset_split.dataset -> train / val`: 输入可索引数据集, 输出两个不重叠的子集. `val_ratio` 控制比例, `seed` 可覆盖 `settings.runtime.seed`, 均未指定时用 42. 输入至少有两个样本.
- `collate.collate -> dataloader.collate`: 可选的批次整理函数. 默认整理可处理同形状张量, `DictCollate` 需要字典样本, `PadCollate` 面向变长张量. `dataloader.batch_size` 显式值优先于旧 `trainer.batch_size` 默认来源; `gradient_accumulation_steps` 是独立的优化设置.
- `identity` 原样保留上游类型; `compose` 按 `left` 后 `right` 串联 transform, 或对两个 loss 等权求和后归一化. `merge` 只拼接数据集; 已知样本结构或合成样本形状不一致时预检拒绝. `sink` 只消费输入, 不产生文件或指标. `checkpoint.checkpoint` 是写入 run 输出目录的产物句柄, 可作为终端输出; 不必连接 `sink`, 也不会因未连接而丢弃文件.
- `dag-runtime` 检查沿透传链的端口类型,模型与优化器绑定,优化器与调度器绑定, 以及目录中可确认的样本和模型契约. 运行时张量形状不靠静态猜测.

### 训练回调

目录版本 `2` 在装配图中提供 `kind: callback`, 快照 IR 继续使用 `version: 1`. `schema-v1` 和 `dag-runtime` 均支持此节点. `训练循环.run -> 训练回调.run` 声明附加关系, 实际运行时机由 Trainer 生命周期钩子决定. 回调是终端节点, 只有一个必连的 `run` 输入. 每个节点必须直连唯一 Trainer 的 `run` 输出, 每个 target 最多出现一次.

| 目录 target | 可编辑参数及默认值 |
| --- | --- |
| `registry:Timer` | `verbose=false`, 开启后在 Worker log 中输出训练耗时摘要 |
| `registry:LearningRateMonitor` | `logging_interval=epoch`, `verbose=false`. `epoch` 在训练 epoch 开始时记录, `step` 在批次结束时按 `batch_idx % 50 == 0` 采样. 开启详细日志后在 Worker log 中显示观测值 |

组件接口和语义预检只解析目录中已注册的 `Callback` 子类. 查询签名时无需构造实例. JSON 快照沿用节点的 `kind`, `target`, `params` 和 `edges` 记录装配关系, 表单默认值以目录为准. 例如 Timer 的 Python 构造默认值为 `verbose=true`, 目录默认值为 `false`.

两条执行路径按节点 ID 升序将回调加入 `TrainSetup.callbacks`, `dag-runtime` 在构建 Trainer 时直接装配. Trainer 按优先级从小到大执行, 同优先级按插入顺序执行. 画布坐标及节点和边的数组顺序属于编辑数据. `DashboardCallback` 由 worker 注入, `ModelCheckpoint` 由 Trainer 按检查点配置构建.

预检使用 `missing_port` 定位缺少输入的节点, `type_mismatch` 定位类型不兼容的边, `unsupported_graph` 定位转接来源, `duplicate_role` 定位重复 target. worker 重编译快照后才构造实例, 构造异常在 `worker_error` 中带回调节点 ID 和 target, 并中止训练启动. 本期运行范围为单进程 CPU 和单 GPU. 验收结果见[训练回调验收](../usage/dashboard-workflow-callback-acceptance.md).

### 训练步图

装配图构建数据和训练组件, 训练步图描述如何处理一个 batch. 训练与验证共用训练步图; 只有训练步调用 CoreModel 的现有手动优化接口. 梯度累积,检查点与控制仍走 XDL 生命周期. 调度器只在优化器实际更新后步进. 省略 `step_graph` 时沿用旧训练适配器.

| 节点 | 输入与输出 | 属性 |
| --- | --- | --- |
| `BatchInput` | 无输入, 输出 `batch` | 恰好一个 |
| `Select` | `batch` -> 一个 `tensor` | `index` (tuple/list, 从 0 开始) 和 `key` (字典) 二选一 |
| `Forward` | `features` -> `predictions` | 使用 Trainer 装配的模型 |
| `LossCall` | `predictions`, `labels` -> `loss` | `component` 为接入 Trainer 的外层损失节点 ID; 返回 0 维浮点张量 |
| `MetricCall` | `predictions`, `labels` -> `value` | `component` 为外层指标节点 ID, `name` 为唯一日志名; 不参与梯度 |
| `WeightedSum` | `left`, `right` -> `loss` | `left_weight` 和 `right_weight` 默认 1, 非负, 不归一化 |
| `StepOutput` | 必需 `loss`, 可选多输入 `metrics` | 恰好一个, 交回优化用标量和日志指标 |

端口的批次,张量,标量和指标类型必须匹配; 不接受表达式或任意组件导入. 预检问题的路径以 `step_graph/` 开头, 运行期异常包含出错节点 ID. 当前仅支持单张量模型输入和输出, 不自动解包嵌套结构.

## 错误码

错误码在 `xdl/workflow/errors.py` 的 `ERROR_CODES` 中封闭声明. 新增错误码必须同时更新本文与前端映射.

| 错误码 | 产生层 | 含义 |
| --- | --- | --- |
| `invalid_snapshot` | Go, Python | 快照不是合法 JSON 对象, 字段类型或形状错误 |
| `unsupported_version` | Go, Python | `version` 缺失或不等于 1 |
| `duplicate_id` | Go, Python | 节点 id 或边 id 重复 |
| `unknown_node` | Go, Python | 边引用了不存在的节点 |
| `unknown_port` | Python | 引用了节点未声明的端口 |
| `missing_port` | Python | 必需输入端口没有入边 |
| `duplicate_edge` | Go, Python | 同一对 (源节点, 源端口, 目标节点, 目标端口) 重复连线 |
| `port_conflict` | Python | 非 `multi` 输入端口已经有一个来源 |
| `dangling_output` | Python | dag-runtime 图的输出端口没有消费方 |
| `self_loop` | Go, Python | 边连接节点自身 |
| `cycle_detected` | Go, Python | 图存在环 |
| `limit_exceeded` | Go, Python | 超出节点数, 边数, 深度, 字节数或长度上限 |
| `invalid_param` | Python | 参数名未声明, 缺必需参数, 类型或范围错误 |
| `unknown_node_kind` | Python | `kind` 不在节点目录 |
| `unknown_target` | Python | `target` 不在该 kind 的目录项 |
| `unsupported_profile` | Python | 节点或图不支持声明的执行 profile |
| `type_mismatch` | Python | 边两端端口类型不兼容 |
| `unreachable_node` | Python | 节点不在任何到 `trainer` 的路径上 |
| `missing_required_node` | Python | 缺少 profile 必需的节点角色 |
| `duplicate_role` | Python | 唯一角色或同一个回调 target 出现多次 (例如两个 `model` 或两个 `registry:Timer`) |
| `path_not_allowed` | Python | `data_path` 是绝对路径或包含 `..` |
| `unsupported_graph` | Python | 图合法但不被当前 profile 的 lowering 支持 |
| `compiler_unavailable` | Go | 语义预检子进程不可用, 超时或返回不可解析结果 |

问题对象形状:

```json
{
  "code": "type_mismatch",
  "level": "error",
  "message": "边 e1: model.module (model) 不能连到 trainer.loss (loss)",
  "path": "edges/0/to/port",
  "node_id": "trainer",
  "edge_id": "e1"
}
```

`level` 只取 `error` 或 `warning`. 只要有 `error`, 快照就不能排队, worker 不能被启动.

## Canonical JSON 与哈希

- Go 写入数据库和磁盘的快照是 canonical JSON: 对象键排序, 紧凑分隔符, `nodes` 与 `edges` 按 `id` 排序.
- `workflow_snapshot_hash` = 该 canonical JSON 字节的 SHA-256 (小写十六进制).
- 数字按提交时的字面量保留 (Go 侧使用 `json.Number`), 避免 `1` 与 `1.0` 产生不同哈希.
- Python 侧不重新实现 canonical 化: worker 直接对 Go 写出的文件字节计算 SHA-256, 与 manifest 中的 `workflow_snapshot_hash` 比对. 不一致时在训练启动前报错.
- `xdl.workflow.WorkflowSnapshot.sha256()` 只用于 Python 内部比对与测试, 不承诺与 Go 字节一致.

## HTTP API

所有端点只通过 loopback / SSH tunnel 使用. 错误响应沿用 `{"error": {"code", "message"}}`; 校验类失败额外带 `issues` 数组.

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/workflows/catalog` | 原样返回节点目录 JSON, 响应体为 `{"catalog": {...}}` |
| `GET` | `/api/workflows/components` | 返回当前 Python 环境下目录组件的可用状态和只读构造签名 |
| `POST` | `/api/workflows` | 请求体是快照; 结构校验 + 语义预检通过后创建, 返回 `201` 与 workflow 对象. `id` 一律由服务端分配, 请求体里的 `id` 不参与语义 |
| `GET` | `/api/workflows?limit=` | 返回 `{"workflows": [workflowSummary]}`, 不含 `snapshot` |
| `GET` | `/api/workflows/:id` | 返回 workflow 对象, 含 `snapshot` |
| `POST` | `/api/workflows/validate` | 请求体 `{"snapshot": {...}}`, 返回 `{"valid", "issues", "snapshot_hash"}`. 只有 `level: "error"` 的问题会让 `valid` 变成 `false` |
| `POST` | `/api/workflows/:id/runs` | 以不可变快照创建 run, 返回 `202` 与 run 对象 |

workflow 对象:

```json
{
  "id": "wf-7f3c1d2e",
  "name": "CIFAR-10 VGG-11 标准训练图",
  "version": 1,
  "execution_profile": "schema-v1",
  "snapshot_hash": "9f2c...",
  "created_at": "2026-11-18T01:00:00Z",
  "updated_at": "2026-11-18T01:00:00Z",
  "snapshot": { "...": "canonical snapshot" }
}
```

run 请求体:

```json
{
  "name": "cifar-run-1",
  "launcher": "none",
  "devices": [0],
  "parent_run_id": "",
  "resume_checkpoint": ""
}
```

省略 `launcher` / `devices` 时使用快照 `settings` 中的值. 其余队列规则 (GPU 互斥, 多卡必须 launcher, checkpoint 恢复沿用父 run) 与模板 run 完全一致.

### 项目作用域与转换入口

工作流不再只属于全局队列. `workflows` 与 `runs` 都带 `project_id` 和 `experiment_id`; 旧记录迁移到 `project_id=default`. 所有读写接口用 `?project_id=<id>&experiment_id=<id>` 显式限定作用域, 缺省只访问默认项目. 跨项目读取 run/workflow/experiment 的详情, 指标, SSE, 产物和续训请求返回 404, 不泄露其他项目内容.

项目根写 `xdl.project.yaml` (`version`, `project_id`, `name`, 相对路径, 环境别名), 不写本机绝对路径. 可选字段 `python_paths` 列出项目根内的相对目录, `bootstrap_imports` 列出导入时会触发组件注册的点分 Python 模块名. 项目目录与产物目录分别绑定; 运行目录为 `<产物根>/<experiment_id>/<run_id>`. 实验保存 `experiment.yaml`, `workflow.json`, `notes.md`; 保存修订使用 `expected_revision` 做乐观并发控制. 运行目录的摘要文件保留名为 `xdl_summary.json` (旧目录可用 `summary.json`, rescan 时以 `xdl_summary.json` 优先); 用户回调不应占用该文件名.

Python worker 的转换动作与语义预检共用同一协议:

| action | 关键输入 | 输出 |
| --- | --- | --- |
| `import` | `source_format=json|yaml`, `snapshot` 或 `yaml` | `snapshot` (v2), `issues`, `differences`, `unsupported` |
| `export` | `snapshot`, `export_options` (`mode=standard|expanded|json`, `output_dir`, `dry_run`) | 包文件摘要, `entrypoint`, `execution_profile`, 预览内容 |
| `analyze_script` | `path`, 可选 `source`/`bindings` | 组件与源码范围, 未解析块, `can_run`, 配置来源 |

- JSON 导入把 v1 的 `kind/target/params` 显式转成 v2 `type/implementation/fields`, 保留节点 ID, 坐标, 边与设置, 不混用 legacy 字段.
- YAML 导入先用 OmegaConf 与 XDL schema 解析, 再映射标准字段. 不能证明等价的键进入 `unsupported`/`differences`, 不静默删除; DAG 训练步无法用标准 YAML 表达时 `available=false`.
- Python 导出默认包用 `setup_from_yaml(BASE/"config.yaml")`; DAG 包用 `WorkflowExecutor.build_setup`; 展开式只支持 schema-v1, 把组件构造与 `optimizer.step()` 写进入口. 所有入口先 `chdir` 到包目录, 不依赖 Dashboard 地址, 数据库或原项目路径.
- 语义预检 (工作流创建/校验, 实验保存, 组件元信息) 按请求作用域里的项目根启动 worker, 在解析自定义组件前应用该项目声明的 `python_paths` 与 `bootstrap_imports`; 组件元信息缓存按项目根隔离. 脚本模式入口的 `OmegaConf.load` 与 `setup_from_yaml` 配置字面量可被冻结与改写, 可选 `script_args` 作为 `sys.argv[1:]` 传递.
- 脚本分析只调用 `ast.parse`, 不 import 用户模块, 不执行顶层代码. 副作用, 动态分支, 动态参数和未注册组件都保留源码行并阻止直接运行; 只有经过目录中已注册且端口匹配的显式绑定才可解除阻断.

模板 run 路径 `POST /api/runs` 保持不变, 旧模板不依赖 workflow.

run 对象在训练开始后提供 `total_train_steps`, 表示 Trainer 计划的全局训练微步数. 进度按 `last_step / total_train_steps` 显示, 续训继承已完成的步数. 历史记录缺少总步数时, 成功的 run 显示完成, 其余 run 不估算百分比.

`GET /api/runs/:id/artifacts` 在检查点条目上返回 `resume_allowed`. 检查点的实际保存步数达到训练总步数时, 显式和快捷续训均在排队前拒绝, 同一任务的较早检查点仍可续训. 新检查点使用 `training-progress.json` 记录 `global_step` 与 `total_train_steps`.

## Python compiler 契约

模块: `dashboard.worker.workflow_compiler`. CLI: `python -m dashboard.worker.workflow_cli`, 从 stdin 读请求, 向 stdout 写结果, 不使用命令行参数解析库.

请求:

```json
{
  "action": "validate",
  "snapshot": { "...": "snapshot" },
  "options": {
    "data_root": "/abs/data",
    "project_root": "/abs/repo",
    "output_path": "/abs/run/config.yaml",
    "system_overrides": {"runtime.output_dir": "/abs/run"},
    "check_registry": true
  }
}
```

- `action` 取 `validate` 或 `compile`.
- `output_path` 与 `system_overrides` 只对 `compile` 生效.
- `check_registry` 为真时额外校验 target 在 XDL registry 中真实存在 (需要能 import xdl 与 torch).

响应:

```json
{
  "ok": true,
  "action": "validate",
  "compiler_version": "workflow-compiler/1",
  "execution_profile": "schema-v1",
  "issues": [],
  "warnings": [],
  "config": { "...": "lowered schema v1 mapping" },
  "config_path": "/abs/run/config.yaml",
  "config_hash": "ab12..."
}
```

- `ok` 为 `false` 时 `issues` 至少有一条 `error`, 且不产生 `config_path`.
- `config` 与 `config_path` / `config_hash` 只在 `action == "compile"` 时出现.
- 进程退出码: `0` 表示请求被正常处理 (无论 `ok`), `2` 表示请求本身不可解析.

## Worker manifest 契约

模板 run 的 manifest 保持现状 (`template_path`, `overrides`, `allowed_paths`, `system_overrides`). workflow run 的 manifest 新增:

```json
{
  "kind": "workflow",
  "workflow_path": "/abs/run/workflow.json",
  "workflow_snapshot_hash": "9f2c...",
  "execution_profile": "schema-v1",
  "config_path": "/abs/run/config.yaml",
  "control_path": "/abs/run/control.json",
  "data_root": "/abs/data",
  "project_root": "/abs/repo",
  "system_overrides": {"runtime.output_dir": "/abs/run"},
  "resume_checkpoint": null,
  "metrics_interval_s": 2.0,
  "metrics_every_n_steps": 1
}
```

Go 只在创建快照和排队时做结构校验; 语义预检在创建时调用 Python compiler 并缓存结果, 因为快照不可变. worker 仍会在启动训练前重新编译一次, 编译失败只产生 `run_error`, 不启动训练进程.

worker 处理顺序:

1. 读取 `workflow_path`, 校验字节哈希等于 `workflow_snapshot_hash`, 不一致立即 `run_error`, 不启动训练.
2. 调用 compiler 做语义校验与编译. 失败时发 `run_error`, 附带 `issues` 与字段路径.
3. `schema-v1` profile: 写 `config.yaml`, 发 `workflow_compiled` 事件, 走 `setup_from_yaml()`.
4. `dag-runtime` profile: 由 `xdl.workflow.executor` 构建 `TrainSetup`, 走 `Trainer.from_setup()`.
5. 训练生命周期, 控制文件, DashboardCallback 与模板 run 完全一致.

`workflow_compiled` 事件载荷: `{"compiler_version", "execution_profile", "config_path", "config_hash"}`. Go 侧记录到 `runs.compiler_version`, 供 run 详情展示.

## Run 指标与预览契约

两个执行 profile 和模板 run 使用相同的事件与存储契约. `metrics`, `train_epoch_end`, `validation_epoch_end` 分别持久化为 `train_step`, `train_epoch`, `validation_epoch`. 三种样本可以位于同一 `(global_step, epoch)`. `global_step` 是累计训练微步, checkpoint 恢复的子 run 继承计数并单独保存历史. `running` 事件携带 `validation_configured` 以区分验证 loader 是否存在. 实际验证结束时允许空指标, 推理采样阶段不发验证结束事件.

- `GET /api/runs/:id/metrics` 保留按 step/epoch 合并的兼容视图. 已有合并行归类为 `legacy`, 保留其原始 ID, 时间戳和数值.
- `?view=recent` 返回最近 2,000 个微步范围内的类型化记录. `?view=overview` 接受包含端点的 `from_step`, `to_step` 和可重复的 `series=<sample_kind>:<metric_name>`, 最多 8 条序列. 每条最多 800 点, 保留首末点与各桶的有效极值.
- 两个视图均返回 `snapshot_event_id`, 验证配置和全程验证摘要. 最新验证结束按 `(epoch, global_step)` 排序. 各指标的最新有效值和最佳值来自完整验证记录. Loss 取最小值, Accuracy 取最大值, 相等时保留更早的记录. Accuracy 保留原始单位. `null` 验证配置表示未知.
- 前端先取快照, 再从 `GET /api/runs/:id/stream?after=<snapshot_event_id>` 回放. 自动重连时 `Last-Event-ID` 优先. 有超过 1,000 条待回放的事件时收到 `resync_required`, 客户端重新获取快照. 日志通过 `GET /api/runs/:id/events?tail=logs` 独立回补.
- 预览任务在 run 输出目录写入临时图片, 关闭后在同一目录原子重命名为 PNG/JPEG/WebP, 然后从 `save_preview()` 返回已完成图片的 `str` / `Path`, 或返回 `{"path": ..., "sample_id": ...}`. `sample_id` 可省略. 主进程发可靠的 `artifact_ready` 事件, payload 包含相对 `path`, `global_step`, `epoch` 和可选 `sample_id`. 后端先索引文件再发通知, 同一 run 内按相对路径合并. 返回 `None` 的既有任务使用目录扫描, 列表保留已报告元数据.

- `GET /api/runs/:id/artifacts` 优先校验并索引 run 已记录的 checkpoint, 包括输出目录内的自定义子目录. 已记录路径失效时, 从默认 `checkpoints/` 发现最新项. 图片扫描每次最多索引 1,000 张, checkpoint 使用独立扫描. 续训仍根据 checkpoint 的训练进度与步数预算判定资格.
- Worker 捕获训练异常时发可靠的 `run_state` (`state: failed`), 可附带 `failure_digest` 对象: `exception_type`, `stderr_tail` (至多 40 行且限制总字节数) 和可选 `last_batch` (最后上报的 batch 步数/轮次). `GET /api/runs/:id` 可返回同一对象. 无摘要的旧 run 或异常退出继续显示 `error_message`; 不会为生成摘要重复持久化完整日志.
- `POST /api/runs/:id/actions/rerun` 仅适用于有冻结工作流的 run. 新 run 沿用同一快照, 记录 `parent_run_id` 和 `config.rerun_from_run_id`, 不加载旧 checkpoint. 归档只在已结束的此类 run 上显示 Rerun.
- `GET /api/runs/:id/events?tail=logs` 仍只回补近端日志. `GET /api/runs/:id/logs/history?before=<event_id>` 反向翻页, `before` 不包含端点且可省略, 返回 `{events, next_before?}`. `GET /api/runs/:id/logs/raw` 以请求开始时的事件 ID 为水位, 按事件 ID 升序流式返回已持久化的 Worker log (UTF-8 纯文本). 三者复用 run 作用域.
- 报告: `GET /api/runs/:id/artifacts` 会把 run 输出目录 `reports/` 顶层的 `*.md` 和 `*.json` 常规非空文件索引为 `kind: "report"` 的产物, 元数据含 `format` (`markdown`|`json`), `extension`, `size_bytes` 与 `modified_at`; 单次扫描最多 100 个, 不递归子目录, 不跟随符号链接. `GET /api/runs/:id/report/:path` 以 `{path, format, content, size_bytes, modified_at}` 返回 UTF-8 文本, 单文件上限 1 MiB. 错误码: `400 invalid_report_path` (路径非法或子目录), `403 report_type_denied` (扩展名不支持, 空文件或非普通文件), `413 report_too_large`, `404 report_not_found`, `422 report_not_utf8`. 前端在 `Artifacts` 的 `Reports` 区域按需读取: Markdown 仅渲染安全子集 (标题, 列表, 表格, 引用, 围栏代码, 强调与 http(s) 链接, 原始 HTML 作为文本, 不执行), JSON 顶层对象/对象数组渲染为表格 (最多 200 行 50 列) 并对其余结构或非法 JSON 给出文本或错误提示. 训练后自动评估钩子 (post-run evaluation hook) 尚未实现, 报告由外部写入 `reports/`.
- 产物列表的 `size_bytes` 可为 `null` (未知); `total_size_bytes` 汇总已知大小, `unknown_size_count` 非零表示合计不完整. `delete_allowed` 供 UI 判断是否展示删除入口, 不代替服务端复验. `DELETE /api/runs/:id/artifact/:path` 仅接受 loopback 服务收到的同源 loopback 请求, 每次针对一个已结束 run 的已索引 checkpoint. 目标必须在 run output 内; 可删除常规文件或标准 XDL 平面 PT/safetensors 目录的已知文件, 不跟随链接或重解析点, 不做递归或批量删除. 正被未结束的续训引用时拒绝. 成功从索引移除并写 `artifact_deleted`; `disk_cleanup_complete: false` 表示文件清理未完成, 需查看服务日志.

### 实验聚合,队列与健康告警

- `GET /api/experiments/:id/summary` 遵从实验所属项目的作用域, 返回 `{experiment_id, runs}`. 按提交时间排列; 每项包含 `run_id`, `submitted_at`, `revision` (未知为 `null`), `metrics` (名称映射到 `{latest, best, direction}`), 可选 `previous_run_id`, `parameters_available` 和 `parameter_diff`. 差异比较两次提交的 manifest `resolved_parameters`; 缺失数据或无前序时 `parameter_diff` 为 `null`, 参数相同为 `[]`, 变更项为 `{key, previous?, current?}`. 参数值按原 JSON 返回, 显式 `null` 不等于参数不存在.
- `/api/runs` 可为 `queued` run 返回一基 `queue_position` 和 RFC 3339 `estimated_start`. 排队数字为当前调度检查顺序, 资源不相交的任务可先行; 无历史或无法估算时省略时间, 不作为资源预约承诺.
- `alerts.non_finite_loss` 默认开启, 可设为 `false`; `alerts.oom` 默认 `false`, `alerts.gpu_temperature_c` 与 `alerts.stall_seconds` 默认为 `0` (禁用). Worker 保留同批的有限指标, 在 `non_finite_metrics` 标注被过滤的值, 不发送裸 `NaN`/`Infinity`. 告警写入既有事件表. `GET /api/alerts?before=<event_id>` 返回 `{alerts, next_before}` (末页游标为 `0`); `GET /api/alerts/stream?after=<event_id>` 发 `alert` SSE, 重连时 `Last-Event-ID` 优先. 两者按项目与可选实验限定, 浏览器通知需用户主动授权.

### 扩展记录来源与模板编辑

- `peers: [{name, url}]` 只接受服务端预配置的命名 HTTP(S) origin (无认证信息, 子路径, query 或 fragment). `GET /api/peers/runs` 返回 `{runs, unavailable}`, 远端只读默认项目, ID 使用 `peer/<name>/<runID>`; `GET /api/peers/runs/{encoded-id}/metrics?view=overview` 读取该 run 的指标. 仅代理固定的列表及指标 GET, 有超时和负载上限, 不跟随重定向, 不转发客户端认证或控制请求. Archive 与 Compare 标明来源, peer 故障不影响本地记录.
- `GET /api/tb/images?dir=<logdir>&run=<name>` 返回 `{artifacts, truncated}`. `GET /api/tb/image/<signed-token>` 在 `tb_roots` 内重读并校验数据. 支持标准 `Summary.Image` 和 `images` 插件 tensor 中的 PNG/JPEG, 单图最多 4 MiB, 单边最多 8192, 最多 16 Mi 像素; 单次索引最多 128 张且扫描独立限额. 不读取任意路径, 不返回其他图像 MIME, 不支持 histogram.
- `GET /api/templates` 的模板项返回 `editable_defaults_yaml` 与 `revision`. 同源 loopback 上的 `POST /api/templates/:id/validate` 和 `PUT /api/templates/:id` 接收 `{revision, yaml}`, YAML 至多 128 KiB, 为可编辑点路径到标量的映射. 缺键保留原默认值; `null` 仅用于可选字段. 两端点均返回 `{template, yaml}` (归一后的映射); 预检复用 catalog 和 Python OmegaConf/XDL schema, 不写磁盘, 保存只更新已有可信定义中的 `fields[].default`, 并发布新 revision. 过期 revision 返回 `409 template_changed`, 不允许替换目标类型,注入新节点,指定任意文件或扩大可写范围.

## ADR

### ADR-1 Python compiler 是 XDL 语义事实源

Go 只做 envelope, 规模, 引用和环检测, 以及资源和进程管理. 节点目录, 端口类型, 参数语义, target 存在性和 lowering 只在 Python 实现一份. 代价是预检需要调用 Python 子进程, 因此需要超时, 临时目录和明确的错误映射; 拿不到 Python 时预检报错而不是放行.

### ADR-2 快照不直接存成可变 YAML

数据库保存 canonical JSON 快照与哈希, 每次 run 固化一份快照文件. YAML 只是编译产物. 这样 UI 布局, 端口关系和 profile 可以版本化, 可重放, 可比较.

### ADR-3 schema-v1 与 dag-runtime 并存

标准训练图继续走 `setup_from_yaml()`, 保持既有训练 API 和旧模板稳定. 真正超出固定训练槽位的图走新 runtime. 不把任意 DAG 塞进顶层 schema, 避免隐式转换和不可解释的特殊情况.

### ADR-4 第一阶段禁止任意 Python 节点

节点 `target` 必须来自节点目录, 不允许浏览器提交 import 路径或代码字符串. dashboard 走 loopback / SSH 不等于输入可信; 任意代码执行会扩大权限, 审计和复现风险.

## 验收

```bash
cd dashboard/frontend && pnpm run test && pnpm run build
cd ../backend && go test ./...
cd ../..
python -m pytest dashboard/worker tests/workflow tests/config -q
ruff check dashboard/worker xdl/workflow tests
ruff format --check dashboard/worker xdl/workflow tests
```

真实浏览器检查: 构建前端后启动 dashboard 服务, 在 1440 / 1280 / 768 / 390 px 下操作节点图, 观察 network, console, SSE 与生成 artifact, 确认无 console error 与页面级横向溢出.

Atomic 节点的 Go API 到 Python compiler / Trainer 真实 CPU E2E 使用 `XDL_DASHBOARD_E2E_PYTHON=<python> go test ./internal/api -run 'TestWorkflowTrainingE2E/atomic-nodes-cpu-demo' -count=1 -v` (工作目录为 `dashboard/backend`).

2026-12-13 的本机验收通过. 该用例经 Go API 创建并排队 atomic v2 快照, worker 重新编译后运行 DAG Trainer, 完成 4 个 epoch 和 64 个训练 step, 并验证 `train/accuracy` 指标与非空 checkpoint 已写入 Dashboard. Python workflow/worker 测试, 前端 87 项测试及生产构建通过; Go `go test ./... -count=1` 通过. 首次 Go 全量执行中的 supervisor 时序用例偶发失败, 单独复跑时也遇到不同的时序断言, 随后的全量重跑通过.

## Run 托管与重启契约

主服务只负责调度与 HTTP; 每个 run 的实际训练进程由独立 supervisor 持有, 这是"停服务不停训练"的跨层契约. 验收见 [Dashboard 停机续跑验收](../usage/dashboard-restart-acceptance.md).

| 层 | 负责 | 不负责 |
| --- | --- | --- |
| Go 主服务 | 实例互斥, 队列调度, 启动权与设备占用, HTTP/SSE, 控制命令序号 | 持有 worker 管道, 在退出时杀训练 |
| supervisor (`/proc/self/exe supervise`) | 独立会话, worker 管道, 事件/指标入库, 产物索引, 终态提交, 回收整棵训练树 | 调度, 抢占设备, 热更新训练代码 |
| Python worker | 训练本身, 读 `control.json`, 上报 `run_state`/`metrics`/`worker_exit` | 队列与设备互斥 |

`runs.status` 仍是 UI 与队列的共同状态源; 新增 `run_supervisors` 记录托管身份, 与 run 一对一:

| 字段 | 含义 |
| --- | --- |
| `version` | 托管协议版. 与当前版本不同的活跃记录按"身份不可核验"处理, 不做兼容猜测. |
| `generation` | 本次启动代次, 同时是 run 级控制 socket 名 (`@xdl-dashboard-run-v1-<generation>`). |
| `boot_id` | 启动时的内核 boot ID, 用于区分"进程已退出"和"宿主已重启". |
| `supervisor_pid` / `supervisor_start` | 主服务进程身份; `supervisor_start` 是 `/proc/<pid>/stat` 第 22 字段启动 token. |
| `worker_pid` / `worker_start` | worker 身份; 不看裸 PID. |
| `pgid` | worker 进程组, 供 supervisor 退出时核验与回收. |
| `released` | 终态已提交且训练树已确认退出; 只有此时才释放 CPU/GPU 占用. |

规则:

- **启动权:** 队列用 `status = 'queued'` 的条件更新取得启动权, 再写托管记录; 失败启动写 `failed` 并释放占用. 交接窗口内 (已取得启动权但 supervisor 未发布身份) 最多启动一次.
- **恢复:** `Recover` 读全部调度相关记录 (不受 UI 列表上限限制) 与未释放占用, 在 HTTP ready 前重建 CPU/GPU, 并行数与活跃视图. 有 supervisor 记录且未释放的 run 不重拉; 已暂停的保持暂停; 无托管记录的活跃旧 run 标记 `interrupted`.
- **终态:** 只有 worker 进程与它派生的子进程全部退出后才提交终态与最终事件, 并与 `released` 同事务提交. 因此"占用仍在"等价于"训练树可能仍在".
- **失联:** supervisor 身份不可核验时, 若 worker 身份仍存活或无法读取, 保留占用并写诊断, 不自动重拉.
- **训练树:** 根进程退出不等于训练结束: launcher 或 rank 可能已被 reparent. 判定结束必须同时看 worker 进程组 (`pgid`), supervisor 会话 (`sid` = supervisor PID) 与进程继承的 `XDL_DASHBOARD_MANIFEST` 环境标记; 任一仍有进程存活就保留占用. 只有三者都查不到 (或宿主已重启) 才标记 `interrupted` 并释放.
- **平台降级:** 没有 Linux 进程原语的平台 (原生 Windows/macOS) 以非托管模式启动: 队列与记录可用, 训练随 Dashboard 结束, 托管记录标记 `interrupted` 而不伪造接管; 实例互斥退化为基于进程创建时间的身份文件, `stop` 直接结束主进程.
- **控制:** 控制命令写入 run 目录下的 `control.json` (原子替换), 序号从该文件已持久化的最新命令继续; 强制终止只经 supervisor 的 run 级 Unix socket, 校验对端 PID/UID 与代次, 不按进程名, 端口或数据库裸 PID 杀进程.
- **平台与承诺范围:** 以上依赖 Linux/WSL 原语 (setsid, flock, subreaper, pidfd). 非 Linux 平台可以运行 Dashboard 与未托管 run, 但不承诺停机续跑; 托管协议版与代次等字段在非 Linux 上没有写入者. 停机续跑只对经过真实训练验收的单卡路径承诺 (CPU 单进程, 单 GPU 单进程); 多卡 `torchrun`/`accelerate` 复用同一套进程树语义, 但真实多 rank 训练未经本机验证, 不承诺. 逐项状态见 [验收文档的支持范围](../usage/dashboard-restart-acceptance.md#支持范围-承诺边界).

## 相关源码

- [xdl/workflow/node_catalog.json](../../../xdl/workflow/node_catalog.json) - 节点目录唯一实体来源.
- [xdl/workflow/errors.py](../../../xdl/workflow/errors.py) - 错误码与问题对象.
- [xdl/workflow/ir.py](../../../xdl/workflow/ir.py) - 快照结构模型与结构校验.
- [xdl/workflow/catalog.py](../../../xdl/workflow/catalog.py) - 节点目录加载与参数校验.
- [xdl/workflow/executor.py](../../../xdl/workflow/executor.py) - dag-runtime 执行器.
- [dashboard/templates/workflows/](../../../dashboard/templates/workflows/) - 共享图 fixture.
- [dashboard/README.md](../../../dashboard/README.md) - dashboard 运行, 托管脚本与 API 说明.
- [dashboard/backend/internal/supervisor/supervisor_linux.go](../../../dashboard/backend/internal/supervisor/supervisor_linux.go) - 每 run supervisor 实现.
- [dashboard/backend/internal/store/run_supervisor.go](../../../dashboard/backend/internal/store/run_supervisor.go) - 托管记录, 启动权与终态事务.
