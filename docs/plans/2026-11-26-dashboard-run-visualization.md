# XDL Dashboard 训练可视化 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 让用户在同一个 run 里判断训练 loss 怎么变, 最近一次验证结果如何, 当前 step 生成了哪些图片, 并能在刷新或重连后复查.

**Architecture:** 沿用 `CoreModel.log`, Trainer 回调, Python worker, Go, SQLite, SSE 和现有运行详情页. 指标按采样粒度读取, 预览制作由任务负责, 图表和图片使用同一个 run 的全局训练微步关联.

**Tech Stack:** Python/PyTorch, Go, SQLite, Preact/TypeScript, uPlot, pytest, Go testing, Vitest.

---

状态为待实施. 下文的接口字段, 刷新时限和点数上限是拟定的实现与验收约定. 路径和命令以仓库根为基准. 先交付指标和验证, 再交付产物预览, 最后交付长跑历史. 每个阶段独立验收.

## 1. 当前行为和改动依据

| 已核对的行为 | 对现场判断的影响 | 实施定位 |
| --- | --- | --- |
| 训练 batch, 训练 epoch 结束和验证 epoch 结束均能生成事件, SQLite 按同一 run, step, epoch 合并标量 | epoch 均值可能覆盖同一步的 batch 值. 页面只监听 batch 和验证两类指标, 因此刷新前后的值也可能不同 | 见任务 1 和 2 |
| uPlot 共用一个纵轴, 最多选择最先发现的四个指标 | 训练指标多时, 已入库的验证值可能不会出现在图上 | 见任务 3 |
| 产物接口扫描 run 目录并给图片返回 URL, 页面显示文件清单 | 无法在面板里直接看图. 训练中生成的新文件不会自动触发现有列表刷新 | 见任务 4 和 5 |
| 历史默认读取最早 10,000 条, 前端收到实时点后裁到 2,000 个点 | 长跑打开页面, 持续观察和刷新后可能看到不同范围 | 见任务 6 和 7 |

## 2. 实现约定

- **指标粒度**由事件类型确定. `metrics` 对应 `train_step`, `train_epoch_end` 对应 `train_epoch`, `validation_epoch_end` 对应 `validation_epoch`. 同一步可以同时存在三类样本. 原始指标名继续由任务记录, 例如 `train_loss` 和 `val_loss`.
- **横轴**沿用 `global_step`, 单位是全局训练微步, 含恢复前已完成的微步. 恢复产生子 run, 用户按 run 查看. 最新验证取最大 `(epoch, global_step)`, 最佳 loss 取最小有限值, 最佳 Accuracy 取最大有限值, 平局取较早的点. 显示 step 和 epoch. Accuracy 使用任务记录的原值, 已有明确单位时才按单位格式化. 分布式展示沿用任务实际记录的聚合口径.
- **历史兼容**通过增量 SQLite 迁移实现. 旧的合并行标记为 `legacy`, 显示为历史记录. 旧 `val_*` 数值仍可见并标记来源. 旧训练行的实际聚合粒度不可从合并值可靠推断, 因此图例显示为历史指标. 无查询参数的指标接口继续接受现有调用. 新视图通过查询参数启用类型化数据.
- **产物边界**沿用 run 输出目录和 PNG/JPEG/WebP 预览白名单. 图像生产者在文件写完后报告, worker 走已有事件通道, Go 索引后通知浏览器. 旧任务通过已有文件扫描发现图片. Checkpoint 保留路径复制, 恢复资格和恢复操作.
- **长跑读法**提供最近窗口和全程趋势, 验证摘要始终根据精确的验证记录计算. 原始历史留在 SQLite, 降采样只用于展示. 方案选用既有的 SQLite 和 SSE, 可随单 run 页逐步交付.

## 3. 实施步骤

### 阶段 A. 让训练和验证数据可信, 可见

#### 任务 1. 锁定来源与验证状态

```text
Scoping source  xdl/trainer/trainer.py
Modify          xdl/callbacks/dashboard_callback.py
Modify          dashboard/worker/train_worker.py
Test            tests/callbacks/test_dashboard_callback.py
```

1. 添加回调单测 `test_dashboard_reports_validation_configuration` 和 `test_dashboard_sampling_only_does_not_emit_validation_scalars`. 模拟有验证 loader, 只有推理采样, 已验证但任务未记录标量三种情况, 并覆盖非主进程.
2. 运行 `python -m pytest tests/callbacks/test_dashboard_callback.py -q`, 确认新增用例在旧行为下失败.
3. 从已构建的 `setup.val_loader is not None` 得到 `validation_configured`. 将可选字段随首个 `running` 事件发送给 Go. 只有推理采样的 run 不应把已有训练均值上报成验证指标. 真验证完成但没有可展示标量时, 保留空指标的验证结束事件用于区分状态. 沿用现有回调和主进程判断.
4. 重跑单测, 核对带验证和不带验证的标量事件及原有回调测试均通过. 对应验收 A2.

#### 任务 2. 持久化带粒度的样本

```text
Modify          dashboard/backend/internal/store/schema.sql
Modify          dashboard/backend/internal/store/store.go
Modify          dashboard/backend/internal/runner/runner.go
Modify          dashboard/backend/internal/api/server.go
Test            dashboard/backend/internal/store/store_test.go
Create          dashboard/backend/internal/api/run_metrics_test.go
```

1. 加入 `TestMetricSampleKinds`, `TestMigrateLegacyMetricSamples` 和 `TestRunMetricsTypedSnapshot`. 在 step 32, epoch 1 写入 batch loss `1.20`, 训练 epoch loss `1.45`, 验证 loss `1.60` 和 Accuracy `0.55`. 再添加有旧表及记录的临时 SQLite 文件和其他 run 的事件.
2. 运行 `(cd dashboard/backend && go test ./internal/store ./internal/api -run 'Test(MetricSampleKinds|MigrateLegacyMetricSamples|RunMetricsTypedSnapshot)$' -count=1)`, 确认旧实现无法独立读出同一步三类值, 或缺少类型化接口.
3. 为 SQLite 样本增量添加 `sample_kind`, 可空 `source_event_id`, 为 run 添加可空 `validation_configured`. 旧行用 `legacy`, 保留原有 ID, 时间和数值. 索引在补齐旧表字段后创建. 新样本按事件身份插入, 在同一事务提交事件和该样本, 提交后才广播. 空验证事件照常落库, 供状态判断. 对写入失败留可定位的错误日志, 保留训练进程现有生命周期.
4. 在 `GET /api/runs/:id/metrics?view=recent` 返回最新的有界类型化样本, 按 step 升序输出, 包含 `sample_kind`, `source_event_id`, `snapshot_event_id`, `validation_configured` 和最近完成验证的时间及 step. `snapshot_event_id` 与样本在同一 SQLite 读事务取得. 现有无 `view` 的调用保留字段和合并视图, 指标点数按合并后行数计算. API 测试同时检查两个接口形式.
5. 重跑用例并运行 `(cd dashboard/backend && go test ./internal/store ./internal/runner ./internal/api)`, 验证重开迁移库, run 隔离, 同一步多样本共存, 空验证完成状态. 对应验收 A1, A2, A4.

拟定的类型化响应片段如下. `snapshot_event_id` 是本次快照已包含的 run 事件水位, 全局事件 ID 允许有间隔.

```json
{
  "snapshot_event_id": 85,
  "validation_configured": true,
  "last_validation": {"epoch": 1, "global_step": 32},
  "metrics": [
    {"id": 50, "source_event_id": 80, "global_step": 32, "epoch": 1, "sample_kind": "train_step", "metrics": {"train_loss": 1.20}},
    {"id": 51, "source_event_id": 81, "global_step": 32, "epoch": 1, "sample_kind": "train_epoch", "metrics": {"train_loss": 1.45}},
    {"id": 52, "source_event_id": 82, "global_step": 32, "epoch": 1, "sample_kind": "validation_epoch", "metrics": {"val_loss": 1.60, "val_accuracy": 0.55}}
  ]
}
```

#### 任务 3. 默认显示 Loss 和验证摘要

```text
Modify          dashboard/frontend/src/api.ts
Modify          dashboard/frontend/src/main.tsx
Modify          dashboard/frontend/src/styles.css
Create          dashboard/frontend/src/run_metrics.ts
Create          dashboard/frontend/src/run_metrics.test.ts
```

1. 在 Vitest 添加纯函数用例, 用五项训练指标加两项验证指标构造 `metrics`. 检查默认序列, 同一步各粒度的数值, 非有限值, 缺失值, 相等最佳值, 乱序和重复的 SSE 事件, 以及切换 run 后丢弃旧响应.
2. 运行 `(cd dashboard/frontend && pnpm exec vitest run src/run_metrics.test.ts)` 确认新断言先失败. 用 `source_event_id` 去重, 旧样本使用独立的历史 ID. 先连接 SSE 并暂存该 run 的实时事件, 拿到快照后合并高于快照水位的事件. 订阅三类指标事件, 并同步 `running` 事件中的验证配置和空载荷验证结束事件. 首次请求失败显示错误及重试, 已有数据时保留上一次结果并提示正在重连.
3. Loss 图默认显示 `train_loss` 折线和稀疏的 `val_loss` 点. 训练 epoch 均值可切换查看, 用单独图例. Accuracy, LR 使用各自纵轴, 可按名字选取其他指标. 任一指标缺失时保留空值, 对一个验证点也显示点标记. 摘要显示最新, 最佳及对应 epoch/step. 界面区分未配置, 等待首轮, 已完成但无标量, 已有结果, 旧 run 没有配置记录时显示配置未知.
4. 重跑 Vitest 和 `(cd dashboard/frontend && pnpm run build)`. 在真实 Overview 选中下面的 CPU fixture, 检查 A1-A3. 该任务的初版摘要可随最近窗口回补, 阶段 C 补齐全程摘要查询. 阶段 A 发布前若最佳值只覆盖当前窗口, 明确标注范围.

### 阶段 B. 训练中查看中间产物

#### 任务 4. 索引生成完成的图片并发送通知

```text
Modify          xdl/callbacks/preview.py
Modify          dashboard/worker/train_worker.py
Create          dashboard/worker/artifact_reporting.py
Modify          dashboard/backend/internal/runner/runner.go
Modify          dashboard/backend/internal/api/artifacts.go
Modify          dashboard/backend/internal/api/system_artifacts.go
Create          dashboard/backend/internal/api/artifacts_test.go
Test            tests/callbacks/test_preview_callback.py
```

1. 添加 `test_preview_reports_completed_image_on_main_rank`, `TestRunArtifactReady` 与 `TestRunArtifactPreviewScope`. 测试临时文件和完成文件, 旧 `save_preview` 返回 `None`, 主进程/非主进程, 重复报告, 另一 run 的文件, 无图情况及列表扫描后元数据.
2. 先运行 `python -m pytest tests/callbacks/test_preview_callback.py tests/callbacks/test_preview_collective.py -q` 与 `(cd dashboard/backend && go test ./internal/api -run '^TestRunArtifact' -count=1)`. 新用例应暴露目前缺少训练中产物通知.
3. 为既有 `PreviewCallback` 加入可选报告接线. 一个接入任务的 `save_preview` 按约定返回已关闭的图片路径和可选 `sample_id`. 生产者在同一目录写临时文件, 完成后原子重命名, 然后返回结果. 旧任务继续返回 `None` 并沿用目录扫描. worker 只在主进程发送低频 `artifact_ready`, 载荷使用相对路径及显式 step, epoch, 可选 sample ID. 报告及文件索引出错时写日志, 训练继续按现有控制链路运行.
4. Go 按 run 输出目录解析并验证允许的图片类型和普通文件, 使用现有 `(run_id, relative_path)` 唯一键写索引. 索引成功后推送 SSE. 列表扫描保留已经报告的业务元数据, 更新文件大小与修改时间. 对重复事件按路径幂等处理. 对旧文件显示已有信息和未知 step. 使用现有图片读取接口提供预览.
5. 重跑 Python 和 Go 测试, 验证报告完成前图片不出现, 完成后可直接访问有效图片, 续训资格仍与已有规则一致. 对应 B1-B3.

```json
{
  "type": "artifact_ready",
  "payload": {
    "path": "previews/step-000032-sample-07.png",
    "global_step": 32,
    "epoch": 1,
    "sample_id": "sample-07"
  }
}
```

#### 任务 5. 加上预览浏览和刷新

```text
Modify          dashboard/frontend/src/api.ts
Modify          dashboard/frontend/src/main.tsx
Modify          dashboard/frontend/src/styles.css
Create          dashboard/frontend/src/run_artifacts.ts
Create          dashboard/frontend/src/run_artifacts.test.ts
```

1. 添加 Vitest 用例覆盖当前 run 的通知, 连续多次产物事件合并刷新, 切换 run, 旧路径元数据缺失及图片请求失败. 运行 `(cd dashboard/frontend && pnpm exec vitest run src/run_artifacts.test.ts)` 确认新行为尚未满足.
2. 在 `Artifacts` 里增加图片预览区, 使用后端 `url` 加载缩略图, 点击打开大图, 显示已知的 step, epoch, sample ID. 支持按相同 sample ID 比较两张图. 图片失败时保留文件名和复制路径, 提供重试. 处理 `artifact_ready` 时合并当前 run 的列表请求. 重连和手动刷新都重新读取索引, 便于查看旧任务生成的文件.
3. 重跑 Vitest 和构建, 按 B1, B2 走真实浏览器流程, 确认图片出现时 worker 仍在运行. 按 B3 回归 checkpoint.

### 阶段 C. 长跑历史和重连恢复

#### 任务 6. 提供最近窗口, 全程趋势和全量验证摘要

```text
Modify          dashboard/backend/internal/store/store.go
Modify          dashboard/backend/internal/api/server.go
Test            dashboard/backend/internal/store/store_test.go
Test            dashboard/backend/internal/api/run_metrics_test.go
```

1. 在临时 SQLite 生成 20,001 个顺序微步的训练样本, step 10,000 注入唯一尖峰, 并在多个 epoch 写真实验证记录. 添加 `TestRunMetricsHistoryViews` 检查窗口, 极值, 边界和验证摘要. 执行 `(cd dashboard/backend && go test ./internal/api -run '^TestRunMetricsHistoryViews$' -count=1)`, 预期旧接口缺少这些视图或返回错误范围.
2. 把 `view=recent` 的默认边界定为最近 2,000 个全局训练微步, 以 SQLite 中可用的最大指标步数为结束锚点. `view=overview` 支持包含端点的 `from_step`, `to_step` 及显式选中的指标系列, 最多 8 条. 按 step 分桶并保留首点, 末点和各桶有效最小/最大值, 稳定去重排序后每条最多 800 个点. 验证摘要读取全部精确验证记录, 与当前图表范围独立. 空值保持空值. 对无效范围, 未知视图或超过序列上限返回 400.
3. 重跑 API 测试并保存 20,001 点 fixture 的返回点数, 首末 step 和真实尖峰值, 对应 C1, C2.

#### 任务 7. 增量更新图表并恢复断线后的状态

```text
Modify          dashboard/backend/internal/api/server.go
Modify          dashboard/frontend/src/api.ts
Modify          dashboard/frontend/src/main.tsx
Modify          dashboard/frontend/src/run_metrics.ts
Test            dashboard/frontend/src/run_metrics.test.ts
Create          dashboard/backend/internal/api/run_stream_test.go
```

1. 添加 `TestRunStreamReplayFromSnapshot` 及前端 reducer 测试, 覆盖首次快照与 SSE 并发, 重复回放, 断线期间超过旧 1,000 条回放上限, 过期 run 请求和 live 窗口裁剪.
2. 执行 `(cd dashboard/backend && go test ./internal/api -run '^TestRunStreamReplayFromSnapshot$' -count=1)` 和 `(cd dashboard/frontend && pnpm exec vitest run src/run_metrics.test.ts)`. 先确认新断言能复现旧回放上限或旧状态覆盖问题.
3. 针对新客户端支持从快照水位打开 run SSE. 自动重连优先采用 `Last-Event-ID`. 存在超预算的积压时发送明确的重新同步通知, 客户端重新请求当前视图和验证摘要, 使用新水位建立订阅. 普通重连也重新读取一次快照, 以补齐可丢弃的 batch SSE. 恢复期间暂停旧连接的图表写入, 只接受当前 run 的新快照及其后的事件. 系统 SSE 继续走原入口.
4. 最近窗口用 `setData` 更新 uPlot, 仅在系列或坐标配置变动时重建. 全程图保留用户选择的范围和系列, 合并刷新请求, API 响应到达后替换降采样数据. 切换 run 时释放旧订阅, 请求和图表.
5. 重跑 Go/Vitest 测试并按 C3 在浏览器做一次离线, 恢复, 刷新, 比对窗口末端和验证摘要.

### 任务 8. 走真实 worker 和浏览器验收

```text
Extend          dashboard/backend/internal/api/workflow_e2e_test.go
Create          dashboard/backend/internal/api/visualization_browser_test.go
Create          dashboard/worker/test_fixtures/preview.py
Use fixture     dashboard/templates/workflows/synthetic-cpu-demo.json
Use fixture     dashboard/templates/workflows/step-graph-cpu-demo.json
Update          dashboard/README.md
Update          docs/md/architecture/dashboard-workflow-ir.md
```

1. 扩展现有 CPU E2E, 在有验证的分类图断言 train step, train epoch 和 validation epoch 的历史记录, 并用不接验证 loader 的图验证配置状态. 保持测试原有的 schema-v1, dag-runtime 和 checkpoint 恢复用例.
2. 为 B1/B2 添加测试专用的两轮预览生产者. 仅在临时模板配置中注册一个 `PreviewCallback` 和可输出固定 PNG 的测试任务, 用已构建的真实 worker 验证报告接线. 用测试同步点控制首张图的完成时机并保留活动窗口. 两张图用同一 `sample_id` 和不同 step, 目录与真实 run 隔离.
3. 增加默认跳过的 `TestRunVisualizationBrowserFixture`. 显式启用时在 `127.0.0.1` 随机端口托管构建好的前端, 启动测试配置并打印页面地址和 fixture run ID. 提供带验证 CPU run, 预览 run 及 20,001 步历史 run. 用浏览器执行验收表中的可见性, 缩略图和缩放操作. 退出测试时清理监听和运行进程.
4. 执行第 5 节的检查命令和第 4 节的验收用例. 记录实际构建版本, run ID, 各项通过/失败, 验证及预览 SSE 时间戳和浏览器展示结果. 将通过验收的契约同步到 Dashboard 使用说明与工作流文档.

## 4. 验收标准

本地时限从测试服务提交相应事件起算, 在本机 loopback, 轻载, 页面已订阅当前 run 的条件下测量. 每项时延重复 3 次, 记录每次结果. 合并前每行都要有测试结果或可复查的人工记录.

| 编号 | 准备和操作 | 通过条件 |
| --- | --- | --- |
| A1 同一步口径 | 在 step 32 写入任务 2 的三个事件, 检查实时页面及重开后的接口数据 | batch `1.20`, train epoch `1.45`, val `1.60` 分别可查. 刷新后值和粒度一致 |
| A2 验证状态 | 分别运行带验证 loader, 无验证 loader, 只做推理采样, 完成验证但无标量的用例 | 页面区分等待, 未配置, 已完成但无标量和有结果. 采样阶段不产生伪造的 `val_*` 值 |
| A3 可见性与延迟 | 先发至少五个训练指标, 再发 `val_loss` 和 `val_accuracy`. 随后发更低 loss 和更高 Accuracy 的一轮验证 | `val_loss` 默认可见且有验证点. Accuracy 在独立区域. 两轮摘要正确更新, 单轮完成后 3 秒内可见, 指标筛选后可找回其他指标 |
| A4 旧数据升级 | 用含合并样本, 验证值和 checkpoint 的旧 SQLite 临时副本启动升级后的服务 | 启动及再次打开成功. 历史值和旧接口可读, 合并行可识别为历史数据, checkpoint 可见 |
| B1 运行中预览 | 页面停留在运行中的 run. 生产者先写临时文件, 再完成重命名并报告一张图片 | 临时文件不出现在画廊. 通知提交后 3 秒内出现一张缩略图, 可点开大图, 并看到正确的 step/epoch. run 仍在运行 |
| B2 对比与恢复 | 在不同 step 报告同一 `sample_id` 的两张图, 重放其中一条通知, 然后重连并切换 run | 两张图可并排查看, 重复事件不产生额外条目. 重连后仍可查看, 切换 run 后只显示所选 run 的图片 |
| B3 产物兼容 | 选有旧图片和可续训 checkpoint 的历史 run, 再用完成训练预算的 checkpoint 验证 | 旧图可打开, 缺省元数据有明确占位. 路径可复制. 已结束且仍有训练预算的 checkpoint 可恢复为子 run, 达预算的只显示相应的产物操作 |
| C1 长历史 | 加载 20,001 步 fixture, 切换最近窗口与全程趋势 | 最近窗口为 `[18002, 20001]`. 全程覆盖 `[1, 20001]`, 选中的训练系列保留 step 10,000 尖峰且最多 800 点. 刷新后的范围一致 |
| C2 全程验证摘要 | 将历史最佳验证点放到最近窗口之外, 查询窄范围再切换范围 | 最近和最佳的数值, step, epoch 与原始验证记录一致, 缩放或降采样不改变摘要 |
| C3 断线和图表更新 | 在历史请求尚未完成时发送实时点, 再离线跨越超过 1,000 个事件并恢复. 测试实时更新时拖动缩放, 以及切换到另一个 run | 捕获到的同一事件只显示一次. 重新同步后的窗口末端和验证摘要与刷新后一致, 本地恢复连接后 5 秒内收敛. 普通实时更新保留当前缩放, run 间无串数据 |
| C4 回归和资源边界 | 跑 CPU E2E, 前端构建, Go 全量测试, 令浏览器断开并触发一次 worker 队列压力测试 | 校验, 排队, 完成和 checkpoint 恢复用例通过. 慢浏览器情况下训练可继续, 原始指标无新增清理行为, 视图数据满足点数预算 |

## 5. 验证命令和交付记录

从仓库根目录执行. Python 解释器需要能导入 XDL 和 PyTorch, CPU E2E 的有效结果包括实际运行了 CPU 子用例. 受控图像用例和浏览器验收使用临时 run, 确认真实 worker 的 run 保持原样.

```bash
python -m pytest tests/callbacks/test_dashboard_callback.py tests/callbacks/test_preview_callback.py tests/callbacks/test_preview_collective.py dashboard/worker/test_event_channels.py -q
(cd dashboard/backend && go test ./...)
(cd dashboard/backend && XDL_DASHBOARD_E2E_PYTHON="$(command -v python)" go test ./internal/api -run '^TestWorkflowTrainingE2E$' -count=1 -v)
(cd dashboard/frontend && pnpm run test && pnpm run build)
```

构建前端后启用计划新增的交互验收用例, 在它打印的页面地址打开 Overview. 选中预览 run 后触发首图同步点, 先确认收到缩略图, 再继续运行. 对长历史 fixture 按 C1-C3 检查范围和重连.

```bash
(cd dashboard/backend && XDL_DASHBOARD_E2E_PYTHON="$(command -v python)" XDL_DASHBOARD_VISUALIZATION_BROWSER=1 go test ./internal/api -run '^TestRunVisualizationBrowserFixture$' -count=1 -v)
```

记录格式可直接复制到实施 PR.

```text
Commit / build
Test environment and fixture
Run IDs
Acceptance IDs and status
A3 / B1 / C3 measured latency
C1 first step, last step, per-series count and spike
Known limitations observed in this implementation
```

## 6. 实施验收记录

2026-11-26, Ubuntu 24.04 WSL, 本机 loopback, headless Chromium, 两个受控 CPU worker 和临时 SQLite. 工作树基线 `c7a8adb`, 前端产物 `index-BgbZ7PSU.js`, `index-BHccaRFU.css`, `index.html` SHA-256 `2cc8a5b6d9f2d5c357a8f3ef65a27320649ffcd151f5ac8f8529ae36246407e0`. 浏览器夹具 run ID 为 `browser-validation`, `browser-preview`, `browser-history-20001`, `browser-typed`.

| 编号 | 结果 | 证据 |
| --- | --- | --- |
| A1 | 通过 | step 32 的实时图例和刷新后的快照分别保留 batch `1.20`, epoch `1.45`, validation `1.60`. 在快照返回前写入三条记录, SSE 从快照水位补齐. |
| A2 | 通过 | Chromium 覆盖等待, 未配置, 已记录和实际验证完成但无标量. Python 回调测试证明仅推理采样不会生成验证结束事件. 旧库配置保持未知. |
| A3 | 通过 | CPU worker 先记录五项训练指标. `val_loss` 默认显示, Accuracy 独立显示, 可筛选 `train_aux`. 三轮时延见下表. |
| A4 | 通过 | 旧库迁移及重新打开成功, 保留样本 ID 42, 时间和验证值, 兼容视图仍读到 Accuracy `0.55`. 旧 checkpoint 索引及路径保留, 产物接口回归覆盖 checkpoint 列表. |
| B1 | 通过 | 临时文件未进画廊, 完成重命名后的三张缩略图均在 run 活动时出现, 浏览器打开大图并检查 step/epoch. |
| B2 | 通过 | 同一 `sample_id` 跨步并排, 重放通知仍为 3 张, 断线恢复保留缩略图, 切换 run 后仅显示当前图片. |
| B3 | 通过 | 旧图缺省元数据占位, 修复后可重试,打开大图并复制路径. CPU 恢复用例从可用 checkpoint 创建子 run, API 拒绝两个已用尽预算的最终 checkpoint. |
| C1 | 通过 | 最近 `[18002, 20001]`, 全程 `[1, 20001]`. 20,001 个训练微步降为 530 个 `train_loss` 点, step 10,000 的值 `90` 保留. |
| C2 | 通过 | 最近,全程及窄范围均以 step 5,000, epoch 1 为最佳, Loss `0.4`, Accuracy `0.87`. 最新原始验证于 step 20,000, epoch 4. |
| C3 | 通过 | 快照中途事件补齐, 回放去重, 恰好 1,000 条仍正常回放. 离线并跨过 1,100 个训练事件后重同步, 重载一致. 增量更新保留拖拽缩放, 切换 run 时释放旧视图. |
| C4 | 通过 | Go 全量,真实 CPU 工作流,12 项 Python 回归,43 项前端测试和构建通过. 两个真实 worker 在浏览器离线期间完成. 慢 stdout 测试验证 batch 压力下训练线程可继续. SQLite 历史未增加清理机制. |

A3/B1 时间使用 SQLite 事件时间和 Chromium 可见性观测时间, C3 从恢复网络开始计时. 以下时间戳为 UTC.

| 检查 | 轮次 | 事件 ID | 提交时间 | 可见时间 | 耗时 |
| --- | ---: | ---: | --- | --- | ---: |
| A3 验证摘要 | 1 | 20056 | 05:42:28.130877 | 05:42:28.177367 | 46 ms |
| A3 验证摘要 | 2 | 20062 | 05:42:28.216246 | 05:42:28.242926 | 27 ms |
| A3 验证摘要 | 3 | 20068 | 05:42:28.272553 | 05:42:28.301165 | 29 ms |
| B1 已解码缩略图 | 1 | 20069 | 05:42:28.675288 | 05:42:28.886982 | 212 ms |
| B1 已解码缩略图 | 2 | 20074 | 05:42:28.913124 | 05:42:29.104305 | 191 ms |
| B1 已解码缩略图 | 3 | 20078 | 05:42:29.123120 | 05:42:29.313800 | 191 ms |
| C3 断线恢复 | 1 | 21205 | 恢复网络 | step 21,102 | 787 ms |
| C3 断线恢复 | 2 | 22306 | 恢复网络 | step 22,202 | 785 ms |
| C3 断线恢复 | 3 | 23407 | 恢复网络 | step 23,302 | 788 ms |

覆盖范围限于本机 CPU 和 Chromium. CUDA 分支按默认开关跳过. 批次事件在既有 worker 队列压力下可以丢弃, 断线回补以已经提交 SQLite 的事件为准. 全程视图限制返回点数, 仍读取所选范围内的原始数据以计算包络.

`codebase-memory-mcp 0.11.0` 已完成仓库索引. `--name xdl` 实际写入 `root-workspace-xdl-xdl-xdl`, 工作区原有 `xdl` 索引的时间戳未更新.

## 7. 独立验收复测

2026-11-26 14:13 (Asia/Shanghai), WSL 本机 loopback, 使用 Python 3.12, CPU worker, 现有 Chromium headless shell 及临时 SQLite. 前端产物 `index-BgbZ7PSU.js`, `index-BHccaRFU.css`. 结论为 10 项通过, B3 未通过, 暂缓合并.

| 编号 | 结果 | 复测证据 |
| --- | --- | --- |
| A1 | 通过 | API 快照和 Chromium 回放验证 step 32 的 batch `1.20`, 训练 epoch `1.45`, 验证 `1.60` 分别保留. |
| A2 | 通过 | Chromium 验证等待, 未配置, 有结果, 完成无标量四种状态, Python 单测验证仅推理采样. |
| A3 | 通过 | 五项训练指标先出现, 默认图例仍显示 `val_loss`, Accuracy 独立显示, 额外指标可手选. 三次验证可见耗时 34, 71, 23 ms. |
| A4 | 通过 | 旧 SQLite 迁移及重开, 样本 ID 42, 时间, 验证值, 兼容视图和旧 checkpoint 索引记录保留. |
| B1 | 通过 | 活动 run 的浏览器实测, 三张图解码可见耗时 205, 192, 196 ms. 临时文件未入画廊, 大图可打开并显示 step/epoch. |
| B2 | 通过 | Chromium 实测同一 sample ID 跨 step 并排, 重复通知去重, 重连补齐和跨 run 隔离. |
| B3 | 未通过 | 旧图预览和默认布局 checkpoint 的续训检查通过. 补测中, 非标准子目录或扫描额度耗尽会让产物刷新清除已记录的 `checkpoint_path`. |
| C1 | 通过 | 最近窗口 `[18002, 20001]`, 全程 `[1, 20001]`. `train_loss` 返回 530 点, step 10,000 的尖峰 `90` 保留. |
| C2 | 通过 | 最近, 全程和缩窄范围都保留 step 5,000, epoch 1 的最佳值, Loss `0.4`, Accuracy `0.87`. |
| C3 | 通过 | 三次断线均跨过 1,100 个训练事件, 恢复分别耗时 786, 79, 785 ms. 恢复后与刷新结果一致, 普通实时更新保留拖拽缩放. |
| C4 | 通过 | Go 全量, 三个真实 CPU 工作流, Python 12 项, 前端 43 项及构建均通过. 浏览器离线期间两个 CPU worker 完成. CUDA 用例按默认开关跳过. |

B3 使用临时 Go test overlay 复现. 为 `checkpoint_paused` run 预设 `checkpoint_path`, 文件位于 `checkpoints/epoch_1` 且进度为 `4/8` 时, 普通产物扫描可读到可续训项. 在同一 run 输出目录添加 `a0000.png` 至 `a0999.png` 后, `GET /api/runs/:id/artifacts` 提前终止扫描. 调用前 run 详情有 `checkpoint_path`, 调用后该字段消失, 产物列表也没有这个 checkpoint. 将文件放在 `saved-models/epoch_1` 的对照用例同样复现. 两种情况下 checkpoint 文件都仍在磁盘. 原因是扫描结束后无条件将 `latestCheckpoint` 写回, 未发现 checkpoint 时会将已有路径置空. B3 复验须确认两种场景下都能保留有效 checkpoint 路径, 在产物列表中找到该项, 并从该项创建续训子 run. 已达预算的 checkpoint 仍应拒绝续训.


## 8. B3 修复复验

2026-11-26, WSL 本机 CPU. 修复前分别复现图片达到扫描上限和非默认子目录这两种 `checkpoint_path` 清空. 修复后两种场景均保留已记录路径, 并在产物列表返回可续训的 checkpoint. 对照测试覆盖扫描开始后 worker 写入的新路径, 以及指向 run 输出目录之外的符号链接.

| 场景 | 产物刷新 | 真实 CPU 续训 |
| --- | --- | --- |
| 默认目录, 前置 1,001 张图片 | 两次刷新均返回 1,000 张图片和原 checkpoint, run 详情路径一致. | 用列表项的相对路径提交, 子 run 继承父 run 和 checkpoint, 从 step 16 续训到 64. |
| `saved-models/epoch_1` | 两次刷新均返回原 checkpoint, run 详情路径一致. | 用顶部 Resume 对应的无路径请求提交, 子 run 继承父 run 和 checkpoint, 从 step 16 续训到 64. |

B3 的两个续训请求通过 Dashboard HTTP 接口复验. 原工作流用例继续验证已达预算的 checkpoint 拒绝续训. Go 全量测试和构建通过. Chromium 预览与重连回归通过, C1 仍返回 530 点. CUDA 用例按默认配置跳过.

Chromium 复验使用真实 CPU 工作流和临时测试服务. 两个场景都在页面点击 Artifacts 的 Refresh, 确认原 checkpoint 路径保留, 且顶部和列表的 Resume 按钮均可见. 图片达到扫描上限时点击列表 Resume, 自定义目录时点击顶部 Resume. 两次请求均返回 HTTP 202, 页面自动选中新建的子 run, worker 从 step 16 续训到 64.

## 9. 合并前独立验收 (2026-11-26 第二轮)

2026-11-26 14:53 (Asia/Shanghai), WSL 本机 loopback, Python 3.12.12, Go 1.27.1, pnpm 12.3.4 / Node 24.19.0, Chromium headless shell 1243 (经 `XDL_VIS_CHROMIUM` 显式指定). 工作树基线 `c7a8adb` 加未提交实现. 前端重新构建产物仍为 `index-BgbZ7PSU.js`, `index-BHccaRFU.css`, `index.html` SHA-256 `2cc8a5b6d9f2d5c357a8f3ef65a27320649ffcd151f5ac8f8529ae36246407e0`, 与第 6 节记录一致. 结论: 11 项全部通过, 同意合并.

执行的命令与结果:

- `python -m pytest tests/callbacks/test_dashboard_callback.py tests/callbacks/test_preview_callback.py tests/callbacks/test_preview_collective.py dashboard/worker/test_event_channels.py -q`: 12 项通过, 含 `test_dashboard_reports_validation_configuration`, `test_dashboard_sampling_only_does_not_emit_validation_scalars`, `test_preview_reports_completed_image_on_main_rank` 和慢 stdout 压力用例.
- `(cd dashboard/backend && go test ./...)`: 全部包通过.
- `(cd dashboard/backend && XDL_DASHBOARD_E2E_PYTHON=... go test ./internal/api -run '^TestWorkflowTrainingE2E$' -count=1 -v)`: synthetic-cpu-demo, dag-runtime-demo, step-graph-cpu-demo 及 `image_limit`, `custom_directory` 两个 B3 续训子用例通过 (36.6 s), CUDA 子用例按默认开关跳过.
- `(cd dashboard/frontend && pnpm run test && pnpm run build)`: 5 个文件 43 项测试通过, tsc + vite 构建成功.
- `(cd dashboard/backend && XDL_DASHBOARD_E2E_PYTHON=... XDL_DASHBOARD_VISUALIZATION_BROWSER=1 XDL_VIS_CHROMIUM=... go test ./internal/api -run '^TestRunVisualizationBrowserFixture$' -count=1 -v)`: 通过 (29.8 s), 夹具 run ID 为 `browser-validation`, `browser-preview`, `browser-history-20001`, `browser-typed`.

| 编号 | 结果 | 本轮证据 |
| --- | --- | --- |
| A1 | 通过 | 快照请求被路由挂起期间写入 step 32 三条记录, 页面按快照水位补齐; 刷新后接口依次返回 batch `1.20`, epoch `1.45`, validation `1.60`/`0.55`, 图例区分 batch 与 epoch mean. |
| A2 | 通过 | 浏览器覆盖等待首轮, 未配置, 完成无标量三种状态及旧 run 配置未知; Python 单测证明仅推理采样不发验证标量. |
| A3 | 通过 | 五项训练指标先入库, `val_loss` 默认图例可见, Accuracy 独立摘要, `train_aux` 可勾选找回. 三轮可见耗时 45, 24, 24 ms. |
| A4 | 通过 | `TestMigrateLegacyMetricSamples` 保留样本 ID 42, 时间, 合并值与旧 checkpoint 索引; 兼容接口仍可读, 重开迁移库成功. |
| B1 | 通过 | `.png.tmp` 未进画廊, 三张缩略图解码可见耗时 207, 198, 196 ms, 大图含 step/epoch, 期间 run 状态保持 running. |
| B2 | 通过 | 重放通知后仍为 3 张; 同一 `sample_id` 跨 step 并排; 断线重连补齐; 切换 run 后画廊清空再恢复. |
| B3 | 通过 | `TestArtifactRefreshPreservesRecordedCheckpoint` 两场景两次刷新均保留路径并返回可续训项; 真实 CPU E2E 从列表项和顶部 Resume 各创建子 run 续训成功; 达预算 checkpoint 拒绝续训用例保持通过. 代码复核: checkpoint 索引先于图片扫描, `RefreshCheckpointPath` 按旧值条件更新, `os.OpenRoot` 约束符号链接越界. |
| C1 | 通过 | 最近 `[18002, 20001]` 共 2,001 样本, 全程 `[1, 20001]` 降为 530 点, step 10,000 尖峰 `90` 保留; 刷新后范围一致. |
| C2 | 通过 | 最近, 全程与窄范围 `[19999, 20001]` 的最佳均为 step 5,000, epoch 1, Loss `0.4`, Accuracy `0.87` (与 step 10,000 平局取较早), 最新为 step 20,000. |
| C3 | 通过 | 实时更新保留拖拽缩放; 三次离线各跨过 1,100 个事件, 恢复耗时 789, 789, 790 ms, 窗口末端与验证摘要 `0.33` 与刷新后一致; 恰好 1,000 条仍正常回放, 超限发 `resync_required`. |
| C4 | 通过 | Go 全量, 三个真实 CPU 工作流, 12 项 Python, 43 项前端与构建通过; 浏览器离线期间两个 CPU worker 正常完成; 慢 stdout 下训练线程不阻塞; 点数预算 800/序列上限 8 在代码与 400 分支中核实. |

本轮时延 (UTC, 事件提交至 Chromium 可见):

| 检查 | 轮次 | 事件 ID | 提交时间 | 可见时间 | 耗时 |
| --- | ---: | ---: | --- | --- | ---: |
| A3 验证摘要 | 1 | 20056 | 06:53:22.109665 | 06:53:22.154999 | 45 ms |
| A3 验证摘要 | 2 | 20062 | 06:53:22.196202 | 06:53:22.220105 | 24 ms |
| A3 验证摘要 | 3 | 20068 | 06:53:22.252764 | 06:53:22.276951 | 24 ms |
| B1 已解码缩略图 | 1 | 20069 | 06:53:22.653577 | 06:53:22.860913 | 207 ms |
| B1 已解码缩略图 | 2 | 20073 | 06:53:22.871219 | 06:53:23.069251 | 198 ms |
| B1 已解码缩略图 | 3 | 20078 | 06:53:23.092872 | 06:53:23.288935 | 196 ms |
| C3 断线恢复 | 1 | 21205 | 恢复网络 | step 21,102 | 789 ms |
| C3 断线恢复 | 2 | 22306 | 恢复网络 | step 22,202 | 789 ms |
| C3 断线恢复 | 3 | 23407 | 恢复网络 | step 23,302 | 790 ms |

与计划的非阻断差异, 供合并时知悉:

1. 计划中的 `TestRunMetricsTypedSnapshot` 断言并入 `TestMetricSampleKinds` (两种接口形式, `source_event_id`, 快照水位, 空验证, run 隔离均覆盖); 浏览器测试文件实际名为 `run_visualization_browser_test.go`. 覆盖等价, 仅命名不同.
2. 本机 Playwright 默认要求 headless shell 1255, 缓存只有 1200/1243, 首次运行因缺省可执行文件失败. 用 `XDL_VIS_CHROMIUM` 指向缓存 1243 后通过. 建议在 dashboard/README.md 的验收命令处注明该环境变量, 或执行 `playwright install chromium` 对齐版本.
3. 前端 Vitest 纯函数用例 (3 + 2 项) 比计划任务 3/5 列举的场景精简, 产物刷新合并, 切换 run, 图片失败重试等交互场景由浏览器夹具实测覆盖, 本轮均通过.
4. `view=overview` 超过 8 条序列返回 400 已在 `server.go` 核实, 现有测试只覆盖非法序列名; 可后续补一条超限用例, 不阻断本次验收.

覆盖范围限于本机 CPU 与 Chromium headless, CUDA 分支按默认开关跳过. 原始指标无新增清理行为, 批次事件在 worker 队列压力下仍可丢弃, 断线回补以已提交 SQLite 的事件为准.
