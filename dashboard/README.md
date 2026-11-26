# XDL Training Observatory

`dashboard/` 是 XDL 的可选训练控制台. 它不改变 `CoreModel + Trainer + Callback` 训练链路, Go 进程负责队列,资源互斥,SQLite 历史和 SSE, Python worker 负责调用 XDL.

## Build

```bash
cd dashboard/frontend
pnpm install
pnpm run test
pnpm run build

cd ../backend
go build -o ../bin/xdl-dashboard ./cmd/xdl-dashboard
```

Windows 下把输出名写成 `../bin/xdl-dashboard.exe`.

构建产物按目录分层, 源码目录不放二进制:

| 产物 | 路径 | 说明 |
| --- | --- | --- |
| Go 源码 | `dashboard/backend/` | `cmd/xdl-dashboard` 是入口, `internal/` 是内部包 |
| Go 最终产物 | `dashboard/bin/xdl-dashboard` (`*.exe`) | `go build` 输出, 已 gitignore |
| Go 中间产物 | 默认进 `GOCACHE`, 不入仓库 | 手工 `go test -o` / `go test -coverprofile` 产物已在 gitignore 覆盖 |
| 前端源码 | `dashboard/frontend/` | 依赖装在 `node_modules/`, 不入库 |
| 前端最终产物 | `dashboard/frontend/dist/` | 由 Go 服务托管, 已 gitignore |

前端依赖和产物都不会进入 XDL Python 基础安装.

## Run

从仓库根目录复制配置并按需修改:

```bash
cp dashboard/config.example.json dashboard/config.json
./dashboard/bin/xdl-dashboard -config ./dashboard/config.json
```

开发时也可以直接 `go run`, 不要从仓库根执行 (根目录没有 `go.mod`):

```bash
cd dashboard/backend
go run ./cmd/xdl-dashboard -config ../config.json
```

默认只监听 `127.0.0.1:8765`. 浏览器访问:

```text
http://127.0.0.1:8765/
```

配置路径会在启动时解析为绝对路径. `database_path`, `output_root`, `data_root`, `frontend_dir`, `template_catalog` 和 `workflow_catalog` 均相对于 `project_root` 解析.

`workflow_catalog` 指向 `xdl/workflow/node_catalog.json`, 是工作流节点目录的唯一实体来源; Go 只读取其中的 `limits` 并把整份 JSON 转发给前端, 不复制节点语义. `compiler_timeout` 限制语义预检子进程的等待时间, 默认 `60s`.

配置中的 `python_executable` 必须指向已安装 XDL 和 PyTorch 的解释器. 如果服务环境只有 `python3`,默认值会尝试 fallback,但它不保证包含 XDL 依赖;生产部署应填写虚拟环境或 conda 环境的绝对路径.

## SSH-only access

服务默认不实现登录系统,也不暴露公网监听. 在工作站上运行 dashboard,从客户端建立 SSH 隧道:

```bash
ssh -N -L 8765:127.0.0.1:8765 user@training-host
```

然后访问本地 `http://127.0.0.1:8765/`. 不要把 `listen_addr` 改为 `0.0.0.0`,除非先在外层增加认证和 TLS.

## Linux systemd

复制并修改 `dashboard/deploy/xdl-dashboard.service.example`. 关键点是使用专用服务用户,固定 `WorkingDirectory`,以及只允许读取 XDL 项目和写入 dashboard output/database 的权限.

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now xdl-dashboard
journalctl -u xdl-dashboard -f
```

## Windows

在 PowerShell 中从仓库根目录启动:

```powershell
$env:PYTHONPATH = (Get-Location).Path
& .\dashboard\bin\xdl-dashboard.exe -config .\dashboard\config.json
```

Windows 多 GPU 使用与 Linux 相同的手动 GPU index 和 `CUDA_VISIBLE_DEVICES` 约束. `nvidia-smi` 必须在 `PATH` 中,或安装在 NVIDIA 默认 `NVSMI` 目录.

## Training workflow

1. 在 `New run` 中选择 XDL 模板.
2. 表单字段只允许 catalog 中的 allowlist,数据路径只能位于 configured `data_root`.
3. 选择 CPU 或实际 NVIDIA GPU index. 同一 GPU 不会被两个活动任务同时占用.
4. 单卡可以使用 single process. 多卡必须选择 `torchrun` 或 `accelerate`.
5. 运行状态,标量指标,stdout/stderr 和 host telemetry 通过 SQLite + SSE 更新. 指标和系统采样默认约 2 秒批量刷新,不会阻塞训练.
6. `Pause` 在 batch 边界生效. `Stop` 和 `Save checkpoint and pause` 等待安全边界并使用现有 `ModelCheckpoint` 保存最后 checkpoint.
7. `Artifacts` 中可复制产物路径, 或为已结束的任务选择尚有训练步数的 checkpoint 恢复. 加载失败时可重试. 恢复会创建新的 run 并保留 parent run 关系, 轮数和步数仍以原配置的总预算为准. 达到训练预算的 checkpoint 只保留复制等产物操作, 显式续训请求也会被拒绝.
8. Runs 进度条按全局已完成微步数占计划总微步数的比例显示. 从 checkpoint 恢复时, 已完成的微步计入总进度.

训练指标与事件历史不会按时间自动删除; 主机遥测 `system_samples` 保留 7 天 (每 256 个样本清理一次). 训练输出目录由每个 run 单独隔离;图片预览只允许读取 run output 内的 PNG/JPEG/WebP 文件.

## 训练图表和图片预览

- `Training pulse` 默认显示 batch Loss 和验证 Loss. 展开 `Series` 可选训练 epoch 均值, Accuracy, LR 和其他指标. 验证摘要展示最新有效值及全程最佳值. 验证状态区分未知, 未配置, 等待首轮, 已完成但无标量和已有结果.
- `Recent` 查看最近 2,000 个训练微步. `Full run` 支持填写步数范围和拖拽缩放, 每条序列最多返回 800 个点. SSE 重连时自动重新读取快照和产物索引.
- `Artifacts` 支持打开图片大图, 复制路径, 加载失败时重试. 具有相同 `sample_id` 的预览可并排比较. 旧图片的 step 和 epoch 显示为未知, 可通过 `Refresh` 扫描已生成的图片.
- 预览任务可通过 `save_preview()` 返回已关闭并原子重命名的图片, 提供可选的 `sample_id` 以启用对比. 事件和 API 的具体契约见 [Run 指标与预览契约](../docs/md/architecture/dashboard-workflow-ir.md#run-指标与预览契约).

## Overview 控制台与 GPU 中长期历史

Overview 采用控制台布局: 顶部 run 状态条 (名称, 状态, epoch/step 进度, 设备数, ETA), 左列 GPU 遥测 + 主机信号, 中列 run 头 + Training pulse, 右列 Facts + Artifacts + 工作队列, 底部全宽 Worker log. 数据字体统一等宽, 面板用角标盒线.

- GPU 遥测按卡展示块字符电平表 (利用率/显存), 温度/功耗 (>=80°C 琥珀告警), 以及利用率 sparkline 与 min/avg/max 统计. 历史窗口 `60s / 5m / 30m / 6h` 可切换, 数据来自 `GET /api/system/gpu-history?window=`, 每卡降采样到 240 点, 统计量用窗口内原始样本计算.
- 卡数自适应: 1-4 卡单列宽行 (22 段电平表), 5-8 卡双列紧凑卡 (12 段), 超过 8 卡双列限高滚动兜底. 无 NVIDIA 样本时显示空态, 不渲染假卡.
- 历史窗口越长刷新越稀疏 (5s/15s/60s/120s); live 电平表仍随 SSE system 事件实时更新.

## 多任务并行与对比实验

调度层按卡互斥 (`deviceOwner`): 设备集不相交的 run 可并行, 8 卡跑 5 个模型 (2+2+2+1+1) 直接排队即并行; CPU run 全局单槽串行; `max_parallel_runs` (默认 0 = 不限) 可收紧总数. 面板三层呈现:

- **run 矩阵**: 状态条下方全宽矩阵, 每个 active run 一行: 对比勾选 / 状态+名称 (点击聚焦) / 占卡色 chip / step 进度 / 最新 train_loss / best val / mini sparkline. 快照按 `view=recent` 每 5s 轮询.
- **跨 run 对比**: 勾选 2-5 个 run 后中列切换为 overlay: 每 run 一色, train 实线 / val 点线, x 轴可切 step 或 epoch 对齐 (各 run 关键点并集, 缺失补 null); 下方对比表给出占卡/步数/耗时/latest loss/best val loss/best val acc. `Exit` 回到单 run 面板.
- **卡归属**: GPU 卡 owner chip 由 `runs[].devices` 推导, 颜色与矩阵/overlay 的 run 色一致 (共享 `run_colors.ts` palette), 点击 chip 聚焦该 run; 无 owner 的卡显示 idle.

## Run archive 与 Host signals 视图

侧栏四项均为真实视图 (不再是锚点):

- **Run archive**: 全量 run 表格. 状态/模板过滤 + 名称或 id 搜索; 列头点击排序 (status/name/progress/submitted/duration, 再点反向); 行内 `Open` 回 Overview 并聚焦该 run. 只读视图, 不做删除/批量操作.
- **Host signals**: 主机详情. live 卡 CPU/内存/磁盘/进程/Disk IO/网络 (后两者速率后端一直采集, 此前未渲染); 历史曲线 CPU%, 内存%, 磁盘读写, 网络收发, 窗口 60s/5m/30m/6h, 来自新端点 `GET /api/system/host-history?window=` (复用 system_samples, 每字段降采样 240 点 + min/avg/max).

## 日间与夜间主题

顶栏的 Sun/Moon 按钮在日间 (暖纸色) 与夜间 (石墨色) 主题间切换, Overview 与 Workflow editor 共用同一套主题 token, 图表轴色与序列配色随主题重建. 选择保存在浏览器 localStorage (`xdl-dashboard-theme`), 未手动选择时跟随系统 `prefers-color-scheme`; `index.html` 的内联脚本在首帧前应用主题, 避免闪烁.

## Workflow editor

`Workflow editor` 视图把画布上的有类型 DAG 变成真实训练对象, 完整契约见
[docs/md/architecture/dashboard-workflow-ir.md](../docs/md/architecture/dashboard-workflow-ir.md).

1. `装配图` 定义数据,模型和优化组件以及它们的接线. DataLoader 可单独设置批量大小, 也可接入数据拆分和批次整理节点.
2. `训练步` 定义如何取出批次张量,运行前向,计算损失和指标. 可从 `插入分类训练步` 开始, 再改端口连线和组件引用. 启用训练步即切换到 `dag-runtime`; 不启用则沿用旧计算逻辑.
3. 连线必须类型兼容; 一个输入端口只允许一个来源, 目录声明为 `multi` 的端口 (例如 `trainer.loss`) 例外.
4. `校验并排队` 依次执行: 本地结构校验 -> `POST /api/workflows/validate` 的 Python 语义预检 -> `POST /api/workflows` 固化快照 -> `POST /api/workflows/:id/runs` 入队.
5. 快照是不可变 JSON: 创建时分配 `wf-` id 并记录 `snapshot_hash`, run 目录固化一份 `workflow.json`, 后续修改 workflow 不影响历史 run.
6. 未提交的草稿只保存在浏览器 localStorage; 服务端只接收通过预检的快照.
7. 非法图在 worker 启动前被拒绝, 不会产生训练进程.

### 执行 profile

| profile | 适用图 | 执行方式 |
| --- | --- | --- |
| `schema-v1` | 能 lowering 到现有 schema v1 的标准训练图 | 生成 `config.yaml` -> `setup_from_yaml()` -> `Trainer` |
| `dag-runtime` | 含分支, 多输入或合并的图 (如 `merge` / `compose`) | `xdl.workflow.executor` 构建 `TrainSetup` -> `Trainer.from_setup()` |

两个 profile 共用同一套队列, GPU 互斥, 控制命令, checkpoint 和 SSE 通道.

### 共享示例图

以下快照是各层测试共用的输入:

- [CIFAR-10 标准图](<templates/workflows/cifar10-demo.json>): 15 个节点, 与 [YAML 示例](<../config/vgg_cifar10_dashboard_demo.yaml>) 的关键字段等价.
- [CPU 冒烟图](<templates/workflows/synthetic-cpu-demo.json>): 6 个节点, 走 `schema-v1`.
- [分支合并图](<templates/workflows/dag-runtime-demo.json>): 走 `dag-runtime` 的旧训练逻辑.
- [CPU 双层训练图](<templates/workflows/step-graph-cpu-demo.json>): 数据拆分,`DictCollate`,按名称取批次字段, 训练与验证共用同一个子图.

### CPU 端到端验证

从仓库根目录运行以下命令. `python` 应来自已安装 XDL 和 PyTorch 的环境.

```bash
(cd dashboard/backend && XDL_DASHBOARD_E2E_PYTHON="$(command -v python)" go test ./internal/api -run '^TestWorkflowTrainingE2E$' -count=1 -v)
```

测试通过 HTTP handler 创建工作流和 run, 使用临时 SQLite 数据库及真实 Python worker 验证两个 profile 的最终训练步数和快照关联. 不启动监听服务, 不需要 GPU 或下载数据. 未设置 `XDL_DASHBOARD_E2E_PYTHON` 时, 常规 Go 测试会跳过此项.

### 训练可视化浏览器验收

先构建前端, 并在测试 Python 环境安装 Playwright 和 Chromium. 以下命令会启动临时 loopback 服务, 驱动真实 CPU worker 和隔离的长历史夹具. 如需使用本机已有的 Chromium 可执行文件, 设置 `XDL_VIS_CHROMIUM`.

```bash
(cd dashboard/backend && XDL_DASHBOARD_E2E_PYTHON="$(command -v python)" XDL_DASHBOARD_VISUALIZATION_BROWSER=1 go test ./internal/api -run '^TestRunVisualizationBrowserFixture$' -count=1 -v)
```

## API quick reference

- `GET /api/health`
- `GET /api/templates`
- `GET /api/system`
- `GET /api/system/stream`
- `GET /api/system/gpu-history?window=60s|5m|30m|6h`
- `GET /api/system/host-history?window=60s|5m|30m|6h`
- `GET /api/runs`
- `POST /api/runs`
- `GET /api/runs/:id`
- `GET /api/runs/:id/metrics` (兼容), `?view=recent|overview` (类型化快照)
- `GET /api/runs/:id/events`, `?tail=logs`
- `GET /api/runs/:id/stream`, `?after=<snapshot_event_id>`
- `POST /api/runs/:id/actions/pause|resume|stop|checkpoint-pause|kill`
- `POST /api/runs/:id/actions/resume-from-checkpoint`
- `GET /api/runs/:id/artifacts`
- `GET /api/runs/:id/artifact/:path`
- `GET /api/workflows/catalog`
- `POST /api/workflows`
- `GET /api/workflows?limit=`
- `GET /api/workflows/:id`
- `POST /api/workflows/validate`
- `POST /api/workflows/:id/runs`

所有 API 都只应通过 loopback/SSH tunnel 使用. SSE 支持 `Last-Event-ID` 重连回放.

工作流相关端点失败时, 错误响应在 `error` 之外额外带 `issues` 数组, 每项包含 `code`, `level`,
`message`, 可选 `path` / `node_id` / `edge_id`. 只有 `level: "error"` 会阻断创建与排队.
