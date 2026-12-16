# Dashboard 节点标准提案

本文是节点粒度与调试工作台的设计提案, 不是当前运行时契约. 当前实现和字段事实以 [dashboard-workflow-ir.md](dashboard-workflow-ir.md) 与 [xdl/workflow/node_catalog.json](../../../xdl/workflow/node_catalog.json) 为准. 本文回答三个问题:

- 一个节点应该承载多少语义.
- 节点如何描述数据, 配置, 执行和结果.
- 调试工作台如何按节点粒度重放, 检查和定位失败.

## 负责什么

- 定义 XDL Dashboard 新节点标准的概念边界和 JSON 形状.
- 规定节点目录, 画布快照, 编译器和 executor 之间的职责.
- 给出从当前 `kind + target + params` 结构迁移到原子节点结构的路径.

## 不负责什么

- 不在本提案中改写 `Trainer`, `CoreModel` 或 `setup_from_yaml()`.
- 不开放浏览器提交 Python 源码, 任意 import 路径或表达式执行.
- 不把 ComfyUI 或 n8n 的通用语义直接搬入 XDL.

## 调研结论

### ComfyUI 的可取部分

ComfyUI 把节点定义为独立的函数操作符. 节点通过多个输入和输出传递强类型数据, 参数既可以是节点内的 widget, 也可以转换为输入端口. 类型使用颜色和连接约束共同表达, 连接失败尽可能在编辑阶段暴露. 节点还有运行, 错误, 缺失, Never 和 Bypass 等状态, 子图可以折叠为可复用节点.

对 XDL 的启发是, `model`, `loss`, `trainer` 这类角色节点过大. 节点应描述一次可定位的操作, 输出应是可被下游消费的句柄或值. 组件构造参数属于字段, 由上游动态提供的值属于端口. 两者不应继续混在一个没有来源标记的 `params` 对象中. [ComfyUI Nodes](https://docs.comfy.org/basic-concepts/nodes.md) [ComfyUI Properties](https://docs.comfy.org/basic-concepts/properties.md)

ComfyUI 的 Bypass 也适合转化为 XDL 的可审计执行模式. 但 XDL 需要把模式限制在有明确透传契约的节点上. 一个节点只有在目录声明 `bypass_output` 映射时才能旁路, 这样不会把训练状态和梯度语义交给界面猜测. [ComfyUI Links](https://docs.comfy.org/basic-concepts/links.md)

### n8n 的可取部分

n8n 将节点的显示信息, 输入输出连接器, 配置属性, 凭据声明和执行方式放在同一个可发现的描述对象中. 节点可以采用声明式执行或程序式执行, 新节点优先使用声明式路径, 只有触发器, 外部依赖和复杂变换才进入程序式路径. 这说明节点标准需要显式区分"节点描述"与"节点执行器", 但不能要求每个节点都写一段自定义执行代码. [n8n Node Base Files](https://docs.n8n.io/connect/create-nodes/build-your-node/reference/base-files.md) [n8n Node Building Style](https://docs.n8n.io/connect/create-nodes/plan-your-node/choose-a-node-building-style.md)

n8n 的数据结构以 item 数组为中心, 节点默认逐 item 处理, 输入字段可以映射到配置字段. XDL 的 batch, tensor, model 和 checkpoint 不能统一压成 item, 但可以借鉴"数据载荷与来源关系显式保存"的做法. 节点结果需要同时记录值摘要, 类型摘要, 样本数量和来源关系. [n8n Data Structure](https://docs.n8n.io/build/work-with-data/understand-n8ns-data-structure.md)

n8n 的 partial execution, pinned data, dirty node 和失败执行回放适合调试工作台. XDL 可以把它们收敛成输入 pin, 节点级执行和快照级重放. 修改节点参数或上游边后, 从受影响节点开始标记 stale, 未受影响的节点可以复用同一 run 的缓存. [n8n Debug Executions](https://docs.n8n.io/build/understand-workflows/understand-executions/debug-executions.md) [n8n Dirty Nodes](https://docs.n8n.io/build/understand-workflows/understand-executions/understand-dirty-nodes.md)

## 设计目标

1. 节点粒度足够小, 每个节点只做一件可命名, 可校验和可重放的事.
2. 节点输入, 输出, 字段和执行策略都由目录声明, 编译器和前端共用同一份描述.
3. 节点的配置来源可区分为常量, 端口引用和运行上下文引用.
4. 节点运行结果可以在调试工作台中查看和复用, 不必重新执行整个训练图.
5. 训练生命周期, 梯度累积, checkpoint 和设备管理继续由 XDL runtime 负责.
6. 旧工作流可以经过显式 lowering 进入新节点图, 不通过隐式字段猜测迁移.

## 新节点的四个面

### 1. 身份面

节点实例只保存实例身份和可变编辑信息:

```json
{
  "id": "forward.train",
  "type": "xdl.train.forward",
  "version": 1,
  "label": "训练前向",
  "position": {"x": 440, "y": 180},
  "mode": "active"
}
```

`type` 是节点目录的稳定类型, 不再把 registry target 当作节点类型. `version` 用于节点语义迁移. `label` 和 `position` 是编辑信息. `mode` 取 `active`, `disabled`, `bypass` 三种值. `bypass` 只能用于目录声明了输出透传关系的节点.

### 2. 数据面

端口描述数据流, 字段描述节点内部配置. 每个输入可以选择一个来源:

- `literal`: 快照中的受约束 JSON 值.
- `port`: 上游节点端口.
- `context`: 由执行 profile 提供的运行句柄, 例如 `context.model` 或 `context.optimizer`.

输入字段和端口使用同一套 `ValueSpec`, 但 `source` 明确标识值的来源. 连接关系仍然只由 `edges` 表达. 一个节点可以同时有数据端口和字段端口, 例如 `LossCall` 的 `predictions` 和 `labels` 是数据端口, `reduction` 是字段.

每个输出声明 `type`, `cardinality`, `optional` 和 `debug`. `cardinality` 取 `one`, `many` 或 `stream`. 当前 XDL 第一阶段只实现 `one` 和 `many`, `stream` 保留给未来事件节点.

### 3. 执行面

节点目录声明执行策略, 节点实例不提交执行代码:

- `construct`: 使用已登记的 XDL 组件构造对象.
- `transform`: 对输入值做纯变换.
- `step`: 在一个 batch 上执行, 可声明是否产生梯度.
- `observe`: 读取运行状态并产生指标, 不改变训练状态.
- `sink`: 写入 artifact 或日志, 不产生下游训练值.
- `control`: 负责分支, 重复或选择, 只在 runtime 明确支持时启用.

每个节点还声明 `cache_policy`, `determinism`, `resource` 和 `failure`:

```json
{
  "execution": {
    "kind": "step",
    "cache_policy": "input_hash",
    "determinism": "seeded",
    "resource": "gpu",
    "failure": {"retry": "never", "partial_output": false}
  }
}
```

`cache_policy` 取 `never`, `input_hash`, `run` 和 `persistent`. 训练参数更新, 随机种子变化, 设备变化和上游结果变化都必须参与输入哈希. runtime 不跨设备复用 GPU tensor.

### 4. 调试面

目录声明节点可以暴露哪些安全摘要, 节点运行时产生统一的 `NodeExecutionRecord`:

```json
{
  "node_id": "loss.cross_entropy",
  "status": "success",
  "started_at": "2026-12-13T00:00:00Z",
  "duration_ms": 14,
  "inputs": [{"port": "predictions", "type": "tensor", "shape": [64, 10], "device": "cuda:0"}],
  "outputs": [{"port": "loss", "type": "scalar", "value_preview": 0.82}],
  "logs": [],
  "error": null,
  "cache": {"hit": false, "key": "sha256:..."}
}
```

调试信息只保存目录允许的摘要. 大 tensor, 模型参数和数据集本体写入受控 artifact, 记录 artifact 引用和大小. 失败记录必须包含 `node_id`, `type`, `phase`, `input_port` 或 `field` 和可读错误码.

## 推荐节点分层

### 原子节点

原子节点是执行和调试的最小单位. 第一批建议包括:

- `data.source`: 构造 dataset.
- `data.split`: 切分 train 和 val.
- `data.transform`: 添加一个 transform.
- `data.batch`: 构造 DataLoader.
- `data.collate`: 构造 collate.
- `model.construct`: 构造 model.
- `model.forward`: 对 batch 做前向.
- `loss.construct`: 构造 loss.
- `loss.evaluate`: 计算一个 loss.
- `metric.evaluate`: 计算一个 metric.
- `optim.construct`: 构造 optimizer.
- `optim.step`: 执行一次 optimizer update.
- `train.loop`: 承载 epoch 和 batch 生命周期.
- `artifact.checkpoint`: 保存 checkpoint.
- `observe.log`: 写入指标和运行日志.

`registry:...` 仍然是构造节点的实现绑定, 但它是节点的 `implementation` 字段, 不再决定节点的 `type`. 一个 `model.construct` 可以选择多个允许实现, 参数 schema 由实现目录提供.

### 组合节点

组合节点只保存一个子图引用和公开端口, 不复制子节点定义. 组合节点必须有输入输出映射, 版本和展开策略. 画布默认显示组合节点, 调试时可进入子图查看原子执行记录.

### 平台节点

平台节点处理运行上下文, 设备, seed, checkpoint 和日志. 它们不参与普通数据变换. 平台节点的结果是 `context` 句柄, 不能被训练 batch 端口直接消费.

## 建议的目录形状

节点目录从当前 `kinds[].inputs`, `outputs` 和 `targets` 扩展为下面的形状:

```json
{
  "type": "xdl.train.loss.evaluate",
  "version": 1,
  "label": "计算损失",
  "group": "训练步",
  "summary": "使用指定损失函数计算可反向传播的标量",
  "profiles": ["dag-runtime"],
  "inputs": [
    {"name": "predictions", "value": {"type": "tensor", "required": true}},
    {"name": "labels", "value": {"type": "tensor", "required": true}},
    {"name": "loss", "value": {"type": "loss", "required": true}}
  ],
  "fields": [
    {"name": "component", "type": "node_ref", "ref_kind": "loss.construct", "required": true},
    {"name": "reduction", "type": "enum", "default": "mean", "options": ["mean", "sum"]}
  ],
  "outputs": [
    {"name": "loss", "value": {"type": "scalar", "debug": "scalar_preview"}}
  ],
  "implementation": {
    "kind": "registered_component",
    "targets": ["torch.nn:CrossEntropyLoss", "torch.nn:MSELoss"]
  },
  "execution": {
    "kind": "step",
    "gradient": "produces",
    "cache_policy": "never",
    "resource": "gpu"
  },
  "debug": {
    "inputs": ["type", "shape", "device"],
    "outputs": ["scalar_preview", "finite_check"]
  }
}
```

这里的 `component` 是显式节点引用, 不再用字符串参数暗中指向装配图节点. `loss` 输入是一个实际构造出的损失句柄, 因此节点可以被独立执行和检查.

## 新快照形状

建议将当前 `WorkflowSnapshot v1` 保留为读取兼容格式, 新格式在快照中使用 `node_graph_version: 2`:

```json
{
  "version": 1,
  "node_graph_version": 2,
  "id": "wf-...",
  "name": "分类训练",
  "execution_profile": "dag-runtime",
  "nodes": [
    {
      "id": "loss.evaluate",
      "type": "xdl.train.loss.evaluate",
      "version": 1,
      "fields": {
        "component": {"node": "loss.construct", "port": "loss"},
        "reduction": "mean"
      },
      "mode": "active",
      "position": {"x": 720, "y": 260}
    }
  ],
  "edges": [
    {
      "id": "e-predictions-loss",
      "from": {"node": "model.forward", "port": "predictions"},
      "to": {"node": "loss.evaluate", "port": "predictions"}
    }
  ],
  "settings": {"runtime": {"seed": 42}},
  "pins": {}
}
```

`params` 在新格式中改名为 `fields`, 并允许字段值是 `literal`, `port` 或 `context` 三种显式来源. `edges` 只负责端口到端口. `pins` 保存调试工作台为某个输入端口固定的样本引用, 不进入生产训练图的语义哈希, 但进入调试执行请求的哈希.

## 调试工作台行为

### 执行粒度

工作台提供三种入口:

1. `执行节点`: 对选中节点执行一次. 所有必需上游输入必须来自成功缓存或 pin.
2. `执行下游`: 从选中节点开始, 只运行受影响的可达节点.
3. `执行工作流`: 按正常 runtime 运行完整训练.

节点执行记录按 `workflow_snapshot_hash`, `node_id`, `input_hash`, `runtime_context_hash` 建立索引. 节点参数, 边, pin, seed, device 或上游输出改变时, 从第一个受影响节点开始标记 `stale`.

### 输入 pin

每个可调试输入端口可以 pin 一个受约束样本. tensor 只保存 shape, dtype, device 和 artifact 引用. 数据集样本只允许保存脱敏摘要或本地 artifact 引用. pin 必须记录生成它的节点版本和类型, 类型不匹配时拒绝使用.

### 状态模型

节点状态统一为:

- `idle`: 没有本次执行记录.
- `ready`: 输入完整且没有错误.
- `running`: 正在执行.
- `success`: 有效输出可供下游使用.
- `stale`: 曾成功但输入或定义已改变.
- `error`: 最近一次执行失败.
- `disabled`: 用户显式关闭.
- `bypassed`: 按目录声明透传.
- `missing`: 节点类型或实现不可用.

状态属于 run 或调试会话, 不写回节点目录. 画布显示状态, 检查器显示最后一次执行记录, 日志面板显示按节点过滤的事件.

### 错误定位

错误对象保留现有 `code`, `path`, `node_id`, `edge_id` 字段, 增加 `phase`, `port`, `field` 和 `retryable`. 预检错误阻止执行. 运行错误只阻止当前节点及其下游, 已完成的独立分支保留可复用状态.

## 当前标准的关键取舍

| 方案 | 取舍 | 结论 |
| --- | --- | --- |
| 继续扩大 `kind + target + params` | 迁移成本最低, 但节点仍把构造, 数据处理, 训练步和调试耦合在一起 | 不采用 |
| 每个 registry 组件直接变成节点 | 颗粒度细, 但用户看到的是 Python 类目录, 训练语义不清, 组件组合难以校验 | 仅作为 implementation 来源 |
| 原子操作节点 + 显式构造句柄 | 端口和调试边界清楚, 需要新增 lowering 和缓存模型 | 采用 |
| 任意代码节点 | 灵活, 但无法静态检查, 无法安全缓存, 破坏复现边界 | 不采用 |
| 继续用整图调试 | 实现简单, 但定位问题和重跑代价高 | 不采用 |

## 迁移路径

### 阶段 1: 目录增加新描述字段

不改现有快照解析. 为目录 kind 增加 `operation_type`, `fields`, `execution`, `debug` 的可选字段. 新字段只用于目录检查和实验性前端展示, 当前 executor 继续读取旧字段.

### 阶段 2: 建立 v1 到 v2 lowering

新增显式 compiler lowering:

- `dataset` -> `data.source`.
- `dataset_split` -> `data.split`.
- `transform` -> `data.transform`.
- `dataloader` -> `data.batch`.
- `model` -> `model.construct`.
- `Forward` -> `model.forward`.
- `loss` -> `loss.construct`.
- `LossCall` -> `loss.evaluate`.
- `MetricCall` -> `metric.evaluate`.
- `optimizer` -> `optim.construct`.
- `trainer` -> `train.loop`.
- `checkpoint` -> `artifact.checkpoint`.

lowering 只生成可验证的显式节点引用. 无法映射的旧节点报 `unsupported_migration`, 不通过默认值猜测.

### 阶段 3: 节点级执行和缓存

先支持无副作用的 `construct`, `transform`, `observe` 和单 batch 的 `step`. 为每类节点实现统一 `NodeExecutionRecord`, artifact 摘要和输入 pin. `train.loop` 暂时只作为完整训练入口, 不拆解已有 Trainer 生命周期.

### 阶段 4: 组合节点和工作台闭环

支持子图折叠, 局部执行, stale 标记, 失败节点重跑和从历史 run 载入 pin. 只有阶段 1 到 3 的执行记录稳定后, 才让组合节点进入公共目录.

## 验收标准

- 目录可以独立描述节点身份, 端口, 字段, implementation, execution 和 debug.
- 同一个节点可以用常量字段或上游端口驱动同一配置项, 两种来源都能被预检定位.
- `model.forward -> loss.evaluate -> metric.evaluate` 可以在单 batch 上执行, 每个节点产生独立记录.
- 修改 loss 字段只让 loss 及其下游变为 `stale`, 上游 model 输出可以复用.
- pin 的 type, dtype, shape 和节点版本不匹配时, 工作台在执行前拒绝.
- 节点失败时能定位到节点, phase, port 或 field, 并保留其他分支结果.
- 当前 v1 快照仍能执行, v2 lowering 失败时返回明确错误, 不静默改写快照.
- 前端节点卡片能显示输入输出类型, 字段来源, 最近状态, duration 和 cache hit.

## 需要先确认的产品决策

本提案默认第一版调试工作台只允许单 batch 和无副作用节点的局部执行, 完整训练仍由 `train.loop` 触发. 如果希望第一版就支持任意 epoch 内部节点的断点恢复, 需要同时改造 Trainer 生命周期, checkpoint 语义和设备状态保存, 这不应与节点标准迁移绑定推进.
