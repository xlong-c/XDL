# XDL Dashboard Callback 节点实施计划

**状态** 已实现并通过隔离验收, 待发布. [训练回调验收记录](../../md/usage/dashboard-workflow-callback-acceptance.md)

**目标:** 在装配图中添加可配置的训练回调, 让同一张图在两个执行 profile 下都通过 Trainer 的生命周期运行回调.

**技术栈:** 现有 Preact/TypeScript 编辑器,Go Dashboard API,Python 工作流编译器和 XDL Trainer.

## 设计决策

- **在装配图附加回调.** 入口为 `装配图 > 节点库 > 运行 > 训练回调`. 连线为 `训练循环.run -> 训练回调.run`, 与检查点节点一致. Callback 节点有一个必连的 `run` 输入, 无输出, 可以给同一 Trainer 连接多个不同回调. 边表达附加关系, 不代表训练完成后才执行. 实际执行时机由回调自身钩子决定, 不引入新的调度器.
- **复用既有 registry 和目录白名单.** 首期只开放 `registry:Timer` 和 `registry:LearningRateMonitor`, 两者均已有实现. 不开放任意导入路径,Lambda 或脚本参数. 构造签名只读, 表单和运行参数仍由目录控制. 相比把所有注册项直接暴露给 UI, 此方案避免把依赖环境或需要额外权限的回调自动变成可运行节点.
- **不放入训练步图, 也不藏在全局设置.** 训练步图处理每批数据流, 无法表达计时,验证等不同生命周期的回调. 全局设置虽少一条边, 但无法在画布上直观看出绑定的是哪个训练循环.
- **保留现有系统回调.** `DashboardCallback` 继续由 worker 加入; `ModelCheckpoint` 继续由检查点节点及结构化配置管理. 不重构 Trainer 的优先级,异常处理或恢复机制. 首期不做 EarlyStopping: 当前实现从 `_latest_val_metrics` 读值, 在 `on_train_epoch_end` 检查, 而当前 Trainer 的当轮验证在训练 epoch 钩子之后. 接入前要另行确认可用指标来源,触发时机和停止状态, 不能仅凭签名就宣称早停可用.

## 节点契约

| 项目 | 决定 |
| --- | --- |
| IR | 保持 v1, 沿用 `nodes[].kind/target/params` 与 `edges`; 不新增 HTTP 路由,数据库字段或 manifest 字段 |
| 节点 | `kind: callback`; 仅装配图; 支持 `schema-v1`,`dag-runtime` |
| 绑定 | 每个回调必须直接接唯一 Trainer 的 `run` 输出, 不允许经 `identity` 等节点间接附加; 同一 target 最多一个, 不同 target 可同时附加 |
| `registry:Timer` | 可编辑布尔项 `verbose` (目录默认 `false`); 其余参数用组件默认值 |
| `registry:LearningRateMonitor` | `logging_interval` 为 `epoch`/`step`, 默认 `epoch`; `verbose` 为布尔值, 默认 `false`; `step` 仍遵从组件既有采样频率 |
| 顺序 | 两条构建路线按节点 ID 升序送入 `TrainSetup.callbacks`; XDL 继续按回调优先级从小到大执行; 同优先级沿用稳定插入顺序. 坐标及边数组顺序不参与调度 |
| 范围 | 首期以单进程 CPU/GPU 为验收范围; 不承诺多进程副作用去重或新增回调内部状态恢复 |

## 实施步骤

### 1. 注册,目录与选择器

- 先在 `dashboard/worker/test_workflow_component_metadata.py` 加回归: 两项按 `kind=callback` 解析成功并有签名; 非目录项不会出现在接口里; 查询不构造对象.
- 在 `xdl/callbacks/__init__.py` 集中注册现有 `Timer`,`LearningRateMonitor`; 复用 `xdl/utils/registry.py` 已有 `CALLBACK_REGISTRY` 和懒加载, 不另建 registry. 在 `dashboard/worker/workflow_catalog.py` 映射 `callback`.
- 在 `xdl/workflow/node_catalog.json` 加节点,端口与表单; 更新 `catalog_version`, 保持 IR `version` 不变. 复用 `dashboard/frontend/src/workflow_editor.tsx` 的节点库与检查器; 在 `dashboard/frontend/src/workflow/catalog.ts` 补充视觉识别. 不可用和 503 降级沿用现有选择器.

### 2. 绑定校验和错误定位

- 先在 `dashboard/worker/test_workflow_validator.py`,`dashboard/frontend/src/workflow/validation.test.ts` 覆盖合法双节点,缺边,错误来源,同 target 重复,非法 target/参数及训练步图误用.
- 在 `dashboard/worker/workflow_validator.py` 和 `dashboard/frontend/src/workflow/validation.ts` 校验直接绑定与唯一性. 缺输入沿用 `missing_port`, 端口类型不符沿用 `type_mismatch`, 实际来源不是 Trainer 时使用 `unsupported_graph`, 同 target 重复使用 `duplicate_role`; 问题定位到回调节点或对应边. 不把整个 `callback` kind 加入唯一角色集合.
- 服务端语义预检仍为最终裁决; 构建前检查回调解析结果为 `Callback` 子类, 在无法加载,类型不符或参数非法时给出可定位问题. 不在预检中实例化. Go 继续转发目录并调用 Python; 无需复制回调规则.

### 3. 接入两条执行路径

- 先在 `dashboard/worker/test_workflow_compiler.py` 写测试: 同一组回调节点在两个 profile 下得到相同的回调类和配置, 各实例只装配一次; 无回调历史快照不变. 测试中用明确的目录默认值和逆序节点 ID 检查参数,顺序及两条路径的一致性.
- `schema-v1`: 在 `dashboard/worker/workflow_compiler.py` 从已验证绑定生成顶层 `callbacks: [{target, params}, ...]`; 复用 `_component_config` 和现有 `xdl/config/setup.py` 的 `build_callbacks`.
- `dag-runtime`: 在 `xdl/workflow/executor.py` 将 `callback` 加入 `SUPPORTED_KINDS`; 将其当作无输出的附加节点, 不参与张量计算. 在构建 Trainer setup 时只取直接相连的回调, 复用 `xdl/config/builder.py::build_callbacks`. 直接调用 executor 时也要拒绝非法绑定和未获目录授权的回调. 两条路径按上述顺序构建, 使用相同的目录默认值; 不把 UI 签名默认值写入快照.
- `dashboard/worker/train_worker.py` 保持平台回调注入行为. 构造失败时报告回调节点和 target 并停止启动, 不继续空跑; 实际钩子异常沿用 Trainer 的错误政策.

### 4. 验收,文档与发布

- 增加隔离浏览器测试 `dashboard/backend/internal/api/workflow_callbacks_browser_test.go` 和 `dashboard/worker/test_fixtures/workflow_callbacks.py`; 在 `dashboard/backend/internal/api/workflow_e2e_test.go` 增加两种 profile 的真实 CPU 回调运行用例.
- 按[验收清单](../../md/usage/dashboard-workflow-callback-acceptance.md)记录结果和证据, 重点验证回调钩子实际执行, 不以节点出现或实例构造代替验收. 更新 `docs/md/architecture/dashboard-workflow-ir.md` 与 `dashboard/README.md`, 刷新 `xdl` 知识图谱.
- 发布时使用同一 `workflow_catalog`,Python 环境和新版前后端. 先用隔离服务验收, 再在无活动训练时重启; 验证现有历史运行可读取. 若需回退, 保留新快照, 在旧版编辑器用不含 callback 的历史图; 不静默删节点或改写历史.
