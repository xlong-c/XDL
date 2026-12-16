# Dashboard 训练回调验收

`训练回调` 已实现, CB-01 至 CB-09 均通过隔离验收. 节点和运行契约见[工作流 IR](../architecture/dashboard-workflow-ir.md#训练回调).

## 验收环境

| 项目 | 记录 |
| --- | --- |
| 日期 | 2026-11-27 (Asia/Shanghai) |
| 版本 | `f38f0ea` 基线加本次工作树变更, 节点目录 `2`, 快照 IR `1` |
| Python | 3.12.12, `XDL_DASHBOARD_E2E_PYTHON=/root/miniconda/envs/xdl/bin/python` |
| Dashboard | Chromium 连接临时 Go 服务 (`http://127.0.0.1:<动态端口>`). 训练用例通过 Go API 入队, 使用临时 SQLite, 输出目录和合成数据 |
| 设备与 profile | 单进程 CPU 和单卡 NVIDIA GeForce RTX 4070 Ti SUPER, 各运行 `schema-v1` 与 `dag-runtime` |
| 发布 | 待发布. 部署地址及部署后的组件接口与历史记录读数随发布验收记录 |

## 结果与证据

| 编号 | 操作 | 结果与可复验的断言 |
| --- | --- | --- |
| CB-01 | 添加训练回调并检查组件接口 | 通过. Chromium 在 `装配图 > 节点库 > 运行` 找到 `训练回调`. `训练步` 节点库没有该项. `GET /api/workflows/components` 返回两个可用的 `callback` 条目, 分别为 `registry:Timer` 和 `registry:LearningRateMonitor`. |
| CB-02 | 切换 target 并查看表单, 签名和端口 | 通过. Timer 的 Python 签名显示 `verbose=true`, 目录表单默认关闭. 切换到 LearningRateMonitor 后可将 `记录间隔` 从 `epoch` 改为 `step`. 浏览器检查每个回调的必连 `run` 输入和零输出. Python 元数据测试向构造函数注入异常, 签名查询仍成功. |
| CB-03 | 将两种回调直连 Trainer, 刷新并回读快照 | 通过. Chromium 拖出两条 `trainer.run -> callback.run` 连线. 刷新后保留 Timer 的 `verbose=true` 和 LR 的 `logging_interval=step`. 保存返回 IR `version: 1`. 清空草稿后从历史打开, 回读快照与草稿的回调节点字段, 参数和两条边一致. |
| CB-04 | 提交非法绑定, 参数和节点 | 通过. 前端与 Python 用例覆盖缺边, 类型不兼容, `identity` 转接, 重复 target, 非法参数, 未准入 target 和训练步图误用. 预检断言问题码及回调节点 ID, 直接 DAG 调用也拒绝各非法图. 浏览器直接提交缺边快照时, 预检返回 `valid: false` 和对应节点的 `missing_port`, 创建返回 400. 两个 profile 的构造失败测试在 `worker_error` 中定位 `z-timer` 和 `registry:Timer`, 并断言 Trainer 尚未构建. |
| CB-05 | 从隔离 registry 移除 Timer, 并独立模拟组件接口 503 | 通过. 旧快照仍显示 Timer 及其连线, 语义预检返回该节点的 `unknown_target`. 切换到可用的 LR 后, 保留回调连线且预检返回 `valid: true`. 新节点默认使用 LR, Timer 标记为不可用并禁选. 接口 503 时草稿的参数和连线仍可读取及保存, 缺边提交仍被拒绝. |
| CB-06 | 两种 profile 运行带双回调的 CPU 合成图 | 通过. `schema-v1` 完成 8 步, `dag-runtime` 完成 6 步, 各训练 1 轮. 每个 run 记录 1 条 `Training completed in` 和 1 条带 `lr=1.000000e-02` 的 `LearningRateMonitor -` 日志. 指标 API 返回 `train_step` 和 `train_epoch`, 产物 API 分别返回 10015 和 9951 字节的检查点条目. |
| CB-07 | 改变位置, 数组顺序及测试优先级 | 通过. 两种 profile 均按 `a-lr`, `z-timer` 顺序各构造一次, 并断言相同目录参数. 回调优先级相同时按该顺序执行同一个 epoch 钩子. 将 Timer 优先级设为 10 后它先执行. 每个 Trainer 各有 1 个 `DashboardCallback` 和 `ModelCheckpoint`. Timer 保存 1 轮耗时, `step` 模式的 LR 保存 1 次 0.01 观测. |
| CB-08 | 回归不含回调的 CPU 图 | 通过. 两种 profile 的 `TrainSetup.callbacks` 均为空. 原有标准 CPU 图和分支 CPU 图分别完成 8 步和 6 步, 指标历史到达末步, 两个 run 均有 9375 字节的非空检查点条目. 已有双层训练图的检查点续训也通过. |
| CB-09 | 单 GPU 复跑两种 profile 的双回调图 | 通过. GPU 0 上 `schema-v1` 完成 8 步, `dag-runtime` 完成 6 步. 两个 run 各记录 1 条 Timer 摘要与 1 条 `lr=1.000000e-02` 日志, 并写入训练步和 epoch 指标. 产物 API 分别返回 10143 和 10079 字节的检查点条目. |

真实训练用例检查 run 成功状态, 不可变快照 ID 和哈希的关联, 以及指标历史到达最后一个训练步. 检查点大小来自本次运行. [Go 训练用例](../../../dashboard/backend/internal/api/workflow_e2e_test.go) · [浏览器夹具](../../../dashboard/worker/test_fixtures/workflow_callbacks.py) · [钩子与构造失败测试](../../../dashboard/worker/test_workflow_compiler.py)

## 复现

从仓库根目录使用安装了 XDL, PyTorch 和 Playwright 的 Python 环境运行. 使用 Playwright 已安装的 Chromium, 或通过 `XDL_VIS_CHROMIUM` 指定本地可执行文件. 带 `XDL_DASHBOARD_E2E_CUDA=1` 的训练命令同时测试 CPU 和 GPU 0. 复验 CPU 时可以省略该变量.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest \
  dashboard/worker/test_workflow_{component_metadata,validator,compiler}.py \
  tests/config tests/utils/test_registry.py tests/callbacks
pnpm --dir dashboard/frontend run test
pnpm --dir dashboard/frontend run build
(cd dashboard/backend && go test ./...)

export XDL_DASHBOARD_E2E_PYTHON="$(command -v python)"
(cd dashboard/backend && XDL_DASHBOARD_VISUALIZATION_BROWSER=1 \
  go test ./internal/api -run '^(TestWorkflowCallbacksBrowser|TestWorkflowComponentsBrowser)$' -count=1 -v)
(cd dashboard/backend && XDL_DASHBOARD_E2E_CUDA=1 \
  go test ./internal/api -run '^TestWorkflowTrainingE2E$' -count=1 -v)
```

本次执行中, 161 项 Python 测试和 87 项前端测试通过, TypeScript/Vite 构建及 Go 全量测试通过. Chromium 的两个用例用时 30.86 秒, CPU 与 CUDA 训练端到端用时 91.34 秒. Python 测试还验证普通 YAML 可继续调用返回回调实例的注册工厂, 缺失目标仍抛出 `ComponentResolutionError`.
