# XDL Training Observatory

`dashboard/` 是 XDL 的可选训练控制台. 它不改变 `CoreModel + Trainer + Callback` 训练链路, Go 进程负责队列,资源互斥,SQLite 历史和 SSE, Python worker 负责调用 XDL.

## 训练脚本

在侧栏选择 `训练脚本`, 也可以从项目文件树打开 Python 文件. 选择 `train/core/posttrain/train_GRPO.py`, 在训练逻辑页点击步骤或参数行号查看源码. 将 `MAX_EPOCHS` 改为 1, 选择 CPU 并确认执行. 页面转到运行监控, 可查看 reward, advantage 和 KL penalty. 先选择实验可以把记录归入该实验. 已有工作流仍可从项目实验页打开.

- 查看时只解析 AST. 概览展示调用和变量引用, 分支, 动态加载及实际设备以运行为准. 一个入口支持一次 XDL `Trainer.fit`, 支持 CPU 或单卡. 显式 `Trainer.device` 需要与选择的设备一致.
- 脚本下拉框与项目文件树会过滤 `build/`, `dist/`, `bdist.*`, `*.egg-info`, `__pycache__` 等生成目录和产物, 不把打包副本混入训练入口.
- 服务配置 `script_roots` 缺省为项目根目录下的 `train/core`, 空数组关闭启动. 外部项目要显式列出可信入口目录. 服务重启后生效. 启动会以服务账号在项目根目录执行完整 Python 代码, 只应在可信项目与本地受控环境中使用.
- 每次提交冻结入口和可识别的单个项目相对路径 `OmegaConf.load` / `setup_from_yaml` 配置 (位置参数或 `config_path` 关键字字面量), 校验摘要并应用参数副本. 源文件保持原样. 依赖和其他文件仍从当前环境加载. 脚本可以通过 `XDL_RUN_DIR` 定位运行目录, 自定义保存路径仍按原脚本执行. 提交脚本时可选 `script_args` (字符串数组), worker 把它们作为 `sys.argv[1:]` 传给脚本 (不经过命令行解析库). 暂不提供脚本快照复跑和断点恢复.

## Build

SQLite 驱动按构建标签自动选择: Linux/macOS 在 `CGO_ENABLED=1` 时使用 mattn/go-sqlite3 (cgo, 需要本机 C 编译器, Linux 通常使用 GCC); Windows 或 `CGO_ENABLED=0` 时使用 modernc.org/sqlite 纯 Go 驱动, 不需要 C 编译器.

```bash
cd dashboard/frontend
pnpm install
pnpm run test
pnpm run build

cd ../backend
go build -o ../bin/xdl-dashboard ./cmd/xdl-dashboard
```

Windows 下把输出名写成 `../bin/xdl-dashboard.exe`, 不需要安装 GCC 或开启 cgo:

```powershell
cd dashboard\frontend
pnpm install
pnpm run test
pnpm run build

cd ..\backend
$env:CGO_ENABLED = '0'
go build -o ..\bin\xdl-dashboard.exe .\cmd\xdl-dashboard
```

前端构建仍需要 Node/pnpm; 未构建 `dashboard/frontend/dist/` 时 Go 后端本身可以编译, `/api/health` 也能就绪, 但浏览器 UI 不可用.

构建产物按目录分层, 源码目录不放二进制:

| 产物 | 路径 | 说明 |
| --- | --- | --- |
| Go 源码 | `dashboard/backend/` | `cmd/xdl-dashboard` 是入口, `internal/` 是内部包 |
| Go 最终产物 | `dashboard/bin/xdl-dashboard` (`*.exe`) | `go build` 输出, 已 gitignore |
| Go 中间产物 | 默认进 `GOCACHE`, 不入仓库 | 手工 `go test -o` / `go test -coverprofile` 产物已在 gitignore 覆盖 |
| 前端源码 | `dashboard/frontend/` | 依赖装在 `node_modules/`, 不入库 |
| 前端最终产物 | `dashboard/frontend/dist/` | 由 Go 服务托管, 已 gitignore |

前端依赖和产物都不会进入 XDL Python 基础安装.

Linux x86_64 发布版可将前端, Go 后端, workflow 节点目录和内置模板一同打入平台 wheel. 构建端需要 Node/pnpm, Go 和 cgo C 编译器:

```bash
cd dashboard/frontend && pnpm install --frozen-lockfile && pnpm run build
cd ../..
XDL_BUILD_DASHBOARD=1 python scripts/build_wheel.py
```

输出文件为 `dist/xdl-0.1.0-py3-none-linux_x86_64.whl`. 安装该文件后可以从任意项目工作目录运行 `xdl-dashboard`, 不需要 checkout 中的 Dashboard 目录. 普通 wheel 不携带服务产物, 可编辑安装则从当前源码仓库查找后端和前端. 该 wheel 打包流程仅支持 Linux x86_64; 仓库当前没有 GitHub Release 或 Windows 预编译发行包, Windows 用户需要按上面的 Build 步骤在本地构建后端和前端.

## Run

在源码仓库执行 `pip install -e .` 和上面的构建步骤后, 使用 `xdl-dashboard` 前台启动. 默认配置, 路径覆盖和多实例示例见 [启动训练面板](../docs/md/usage/xdl-install-and-verify.md#启动训练面板).

也可以直接运行 Go 后端.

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

配置路径会在启动时解析为绝对路径. `database_path`, `output_root`, `data_root`, `frontend_dir`, `template_catalog` 和 `workflow_catalog` 均相对于 `project_root` 解析. `data_roots` 默认为 `[]`, 用于显式授权 `data_root` 中的软链指向外部目录. 列表中的相对路径也以 `project_root` 为基准.

例如, WSL 中 `data/polyp` 指向 `/mnt/f/dataset/polyp` 时, 可在本机配置中设置 `"data_roots": ["/mnt/f/dataset/polyp"]`, 并在表单填 `polyp`. 配置修改需要重启 Dashboard. `data_directory` 接受相对 `data_root` 的路径, `.` 表示根目录. 后端解析已有的路径前缀并检查实际目标, 因此下载任务可填写尚未创建的子目录. 训练进程的文件访问范围由系统权限决定.

`workflow_catalog` 指向 `xdl/workflow/node_catalog.json`, 是工作流节点目录的唯一实体来源; Go 只读取其中的 `limits` 并把整份 JSON 转发给前端, 不复制节点语义. `compiler_timeout` 限制语义预检子进程的等待时间, 默认 `60s`.

配置中的 `python_executable` 必须指向已安装 XDL 和 PyTorch 的解释器. 如果服务环境只有 `python3`,默认值会尝试 fallback,但它不保证包含 XDL 依赖;生产部署应填写虚拟环境或 conda 环境的绝对路径.

## 托管启动与 restart

Linux/WSL 上推荐用 `scripts/dashboard.sh` 管理主服务, 它只管理 Go HTTP/队列主进程:

```bash
export XDL_DASHBOARD_CONFIG=dashboard/config.json   # 可选, 默认即此路径; 用于隔离实例
bash scripts/dashboard.sh start
bash scripts/dashboard.sh status
bash scripts/dashboard.sh stop
bash scripts/dashboard.sh restart
```

`XDL_DASHBOARD_BINARY` 可指向自定义构建产物, 便于测试与多版本并存; 该变量只影响脚本使用的可执行文件.

`start` 等到 `/api/health` 返回 `ready: true` 才退出 (不是只等端口, 前端产物缺失也能正确判定), 并在同一数据库上拒绝启动第二个实例; `stop` 会先冻结新调度, 再给主进程发 `SIGTERM`, 已交付给 supervisor 的训练进程不受影响, 重复 `stop` 幂等; `restart` 先构建到同目录临时文件再原子替换二进制, 构建失败时旧服务继续运行.

每个 run 由自己的 supervisor 进程持有 (独立会话 + `/proc/self/exe supervise`), supervisor 直接持有 worker 管道, 把日志, 事件, 指标和终态写入同一个 SQLite. 因此主服务停机期间训练继续推进, 重启后按原 run ID 接回指标, 设备占用和控制; 不靠 checkpoint 新建 run. 已确认退出的训练才会释放 CPU/GPU 占用, supervisor 身份无法核验时保留占用并写入诊断, 不自动重拉.

运行中的实例靠 `<database>.instance` 与同目录锁文件做互斥: 不要在服务运行时删除或替换数据库文件/目录, 否则旧进程仍在监听端口, 新实例会因端口占用退出并把实例文件留在陈旧状态.

run 状态表 `run_supervisors` 记录协议版, 启动代次, boot ID, supervisor/worker PID 与内核启动 token, 进程组和释放标记. 控制文件 `control.json` 由原子替换写入, 命令序号在重启后从该文件继续; 强制终止只经 supervisor 的 run 级 Unix socket (校验对端 PID/UID) 触发, 不按进程名, 端口或数据库中的裸 PID 杀进程.

**支持范围:** 停机续跑只对已验收的单卡路径承诺. CPU 单进程与单 GPU 单进程 (devices 只有一个) 都跑过真实训练验收 (`synthetic-classification`: 真实 XDL worker, 单 GPU 那份确认 worker 出现在 `nvidia-smi --query-compute-apps` 且 `CUDA_VISIBLE_DEVICES=0`). 多卡 (`torchrun`/`accelerate`) 走同一条托管链路 (supervisor 持有 launcher, 强制终止按进程组覆盖所有 rank, 占用只在整棵 rank 树退出后释放), 但真实多 rank 训练 (CUDA/NCCL) 未在多于一张卡的机器上验证, **不承诺**, 待验步骤见 [多 GPU 待验](../docs/md/usage/dashboard-restart-acceptance.md#多-gpu-待验-r10).

托管依赖 Linux 进程原语 (setsid, flock, subreaper, pidfd). 非 Linux 平台以非托管模式启动 (见下文 Windows), 可以运行 Dashboard 与 run, 但不提供停机续跑承诺.

释放设备占用前必须先确认整棵训练树已退出: supervisor 与 worker 根进程之外, 还要检查 worker 进程组, supervisor 会话和进程继承的 `XDL_DASHBOARD_MANIFEST` 环境标记. 任一命中即保留占用并写诊断, 不自动重拉. 旧版已启动的活跃 run 不能原地转换: 首次升级前须让其自然结束或另行安排. 前端静态资源更新后刷新页面即可, 不需要热更新 Go 进程. 停机和重启的验收步骤见 [Dashboard 停机续跑验收](../docs/md/usage/dashboard-restart-acceptance.md).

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

Windows 上推荐用 `scripts/dashboard.ps1` (PowerShell 5.1+) 管理主服务, 用法与 Linux/WSL 的 `scripts/dashboard.sh` 对应:

```powershell
$env:XDL_DASHBOARD_CONFIG = 'dashboard/config.json'   # 可选, 默认即此路径; 用于隔离实例
.\scripts\dashboard.ps1 start
.\scripts\dashboard.ps1 status
.\scripts\dashboard.ps1 stop
.\scripts\dashboard.ps1 restart
```

`XDL_DASHBOARD_BINARY` 可指向自定义后端 (默认 `dashboard/bin/xdl-dashboard.exe`), `XDL_DASHBOARD_READY_TIMEOUT` 控制就绪等待秒数 (默认 `30`). `start` 会合并 stdout/stderr 到 `<数据库目录>/dashboard.log`, 等到 `/api/health` 返回 `ready: true` 才退出, 重复 `start` 不会启动第二个实例; `stop` 幂等, 发现陈旧 `.instance` 文件时交给 Go 侧报错而不会误杀其他进程; `restart` 先 `go build` 到 `<binary>.new`, 构建失败时旧服务继续运行, 成功后才停止旧进程, 复制替换二进制并重新启动 (Windows 运行中的 exe 不可覆盖). 脚本不会自动构建二进制, 首次使用前请先执行 Build.

Windows 上 Dashboard 以非托管模式运行: 启动时打印 "run supervision is unavailable" 告警, 队列, 记录, SSE 与 UI 正常, 但训练进程与 Dashboard 同生共死, 不提供停机续跑, 也没有实例锁 (只有一个最佳努力的 `.instance` 身份文件). `xdl-dashboard.exe status` 可用; `xdl-dashboard.exe stop` 校验进程创建时间后直接结束主进程, 没有优雅退出, 成功后同时清理 Instance 文件. 需要续跑能力请用 Linux 或 WSL.

Windows 多 GPU 使用与 Linux 相同的手动 GPU index 和 `CUDA_VISIBLE_DEVICES` 约束. `nvidia-smi` 必须在 `PATH` 中,或安装在 NVIDIA 默认 `NVSMI` 目录.

### CPU / CUDA / Intel XPU accelerator

- `New run`, workflow editor 和 script inspector 都支持 CPU, CUDA, Intel XPU 与 auto. 显式 CUDA/XPU 需要从相应 provider 返回的设备清单选择 ID; auto 不选具体 ID, 并独占整个 Dashboard 队列, 直到 worker 退出, 防止框架自动选择 GPU 时与其他任务争用.
- Backend 汇总 NVIDIA `nvidia-smi` 与 Intel XPU telemetry. Linux/有 Intel XPU Manager CLI 的环境通过 `xpu-smi` (优先) / `xpumcli` 获取 discovery 与 CSV 遥测. Windows 上若 CLI 不可用, Dashboard 使用其 worker Python 解释器中的 PyTorch XPU 后端发现设备并采样 `mem_get_info` 的实际显存总量/已用量; 当前不从 Windows PyTorch 路径推断利用率, 功耗或温度, 不支持的指标省略并在前端显示 `—`. Windows 探针每 10 秒采样一次, 并去掉继承的 `ZE_AFFINITY_MASK` 以便列出物理设备; 真正训练进程仍由 runner 设置所选设备掩码.
- 显式 XPU run 会注入 `ZE_AFFINITY_MASK=<id1>,<id2>`; CUDA run 注入 `CUDA_VISIBLE_DEVICES=<id1>,<id2>`. `accelerator` 已进入模板, workflow 与 script 提交请求及 run config. 设备 ID 验证按 accelerator 分开; scheduler 目前按数字 ID 记占用, 因此 CUDA 0 与 XPU 0 同时存在时会保守地互斥 (只影响并发, 不会误并行).
- XPU provider 有 fixture 测试并已在 Windows Intel Arc B390 上实测 PyTorch 设备发现、实测显存及 `ZE_AFFINITY_MASK=0` 训练. Windows 路径不覆盖利用率/功耗/温度; 若需这些指标, 仍须 Intel XPU Manager CLI. 其他操作系统的 CLI discovery/dump 路径仍以 fixture 测试覆盖, 未声称在本机通过真实 CLI 验收. `ZE_AFFINITY_MASK` 值校验为非负设备 ID; 非法 accelerator 声明直接失败, 不静默回退.

## Training workflow

1. 在 `New run` 中选择 XDL 模板.
2. 表单字段只允许 catalog 中的 allowlist. `data_directory` 的实际目标必须位于 `data_root` 或明确授权的 `data_roots` 内.
3. 选择 CPU, CUDA, Intel XPU 或 auto. 显式 CUDA/XPU run 需选实际设备; 同一设备不会被两个活动任务同时占用, auto run 会独占队列.
4. 单卡可以使用 single process. 多卡必须选择 `torchrun` 或 `accelerate`.
5. 运行状态,标量指标,stdout/stderr 和 host telemetry 通过 SQLite + SSE 更新. 指标和系统采样默认约 2 秒批量刷新,不会阻塞训练.
6. `Pause` 在 batch 边界生效. `Stop` 和 `Save checkpoint and pause` 等待安全边界并使用现有 `ModelCheckpoint` 保存最后 checkpoint.
7. `Artifacts` 中可复制产物路径, 或为已结束的任务选择尚有训练步数的 checkpoint 恢复. 加载失败时可重试. 恢复会创建新的 run 并保留 parent run 关系, 轮数和步数仍以原配置的总预算为准. 达到训练预算的 checkpoint 只保留复制等产物操作, 显式续训请求也会被拒绝.
8. Runs 进度条按全局已完成微步数占计划总微步数的比例显示. 从 checkpoint 恢复时, 已完成的微步计入总进度.

每次打开 `New run` 都会重新请求模板列表. 模板 catalog, 字段定义或源配置保存后, 后端在下一次适用请求时重读, 尝试间隔至少一秒. 解析失败时沿用上一版并提示. 已打开的旧表单提交时会收到 `409 template_changed`, 可按 Escape 关闭后重新打开. 新入队任务将提交版本的源配置保存到自己的 `template.yaml`. 升级前已入队的任务继续读取原 manifest 记录的路径. 旧版 Polyp 试用任务的 `./data` 参数与新版的 `polyp` 语义不同, 重新提交时使用新路径.

训练指标与事件历史不会按时间自动删除; 主机遥测 `system_samples` 保留 7 天 (每 256 个样本清理一次). 训练输出目录由每个 run 单独隔离;图片预览只允许读取 run output 内的 PNG/JPEG/WebP 文件.

## 训练图表和图片预览

- `Training pulse` 默认显示 batch Loss 和验证 Loss. 展开 `Series` 可选训练 epoch 均值, Accuracy, LR 和其他指标. 验证摘要展示最新有效值及全程最佳值. 验证状态区分未知, 未配置, 等待首轮, 已完成但无标量和已有结果.
- `Recent` 查看最近 2,000 个训练微步. `Full run` 支持填写步数范围和拖拽缩放, 每条序列最多返回 800 个点. SSE 重连时自动重新读取快照和产物索引.
- `Artifacts` 支持打开图片大图, 复制路径, 加载失败时重试. 具有相同 `sample_id` 的预览可并排比较. 旧图片的 step 和 epoch 显示为未知, 可通过 `Refresh` 扫描已生成的图片.
- 预览任务可通过 `save_preview()` 返回已关闭并原子重命名的图片, 提供可选的 `sample_id` 以启用对比. 事件和 API 的具体契约见 [Run 指标与预览契约](../docs/md/architecture/dashboard-workflow-ir.md#run-指标与预览契约).
- 检查点显示已知体积和未知项; 仅对已结束 run 的受管检查点提供二次确认删除, 正被续训使用时拒绝. 删除入口只在符合条件的本机同源服务中使用.
- `Artifacts` 中的 `Reports` 自动发现 run 输出目录 `reports/` 顶层的 `*.md` 和 `*.json` 报告 (单次最多 100 个). 选择报告后展开读取并只读呈现: Markdown 渲染标题, 段落, 列表, 表格, 引用, 围栏代码和 http(s) 链接; JSON 的顶层对象和对象数组渲染为结构化表格 (最多 200 行, 50 列, 超出时提示), 其余或非法 JSON 保留文本/错误提示. 报告中的原始 HTML 一律按文本显示, 不执行脚本. 单个报告上限 1 MiB 且须为 UTF-8 和常规非空文件; 不跟随符号链接, 不读取子目录. 加载失败可重试, 可复制报告路径.

## Overview 控制台与 GPU 中长期历史

Overview 采用控制台布局: 顶部 run 状态条 (名称, 状态, epoch/step 进度, 设备数, ETA), 下方左中主区为 GPU 遥测 + 主机信号 / run 头 + Training pulse / 紧贴其下的 Worker log; 右侧为 Facts + 工作队列 + Artifacts. 数据字体统一等宽, 面板用角标盒线.

- **主区与右栏解耦**: Worker log 位于左中列正下方 (仅隔 14px), 不再被右栏高度推到整页底部; 右栏限高并独立滚动, 训练时首屏同时看到状态条, 活跃 run 矩阵, GPU/Host, 曲线和日志. 2K (2560x1440) 下主区域最大 2240px 宽, 日志体在视口高度 >=1200px 时自动增高.
- GPU 遥测按卡展示块字符电平表 (利用率/显存), 温度/功耗 (>=80°C 琥珀告警), 以及利用率 sparkline 与 min/avg/max 统计. 历史窗口 `60s / 5m / 30m / 6h` 可切换, 数据来自 `GET /api/system/gpu-history?window=`, 每卡降采样到 240 点, 统计量用窗口内原始样本计算.
- 卡数自适应: 1-4 卡单列宽行 (22 段电平表), 5-8 卡双列紧凑卡 (12 段), 超过 8 卡双列限高滚动兜底. 无加速器样本时显示空态, 不渲染假卡.
- 历史窗口越长刷新越稀疏 (5s/15s/60s/120s); live 电平表仍随 SSE system 事件实时更新.
- 失败 run 的 Facts 可展开异常类型,最后上报 batch 和有界的 stderr 尾部; 旧记录没有摘要时保留错误文本. Worker log 可搜索完整历史,筛选 WARN/ERROR 和下载原始日志; 历史按页加载, 列表只渲染当前窗口.
- 健康告警可从概览和顶栏铃铛查看. `alerts.non_finite_loss` 默认开启; `oom`, `gpu_temperature_c`, `stall_seconds` 按需配置. 桌面通知需要手动启用.

## 多任务并行与对比实验

调度层按卡互斥 (`deviceOwner`): 设备集不相交的 run 可并行, 8 卡跑 5 个模型 (2+2+2+1+1) 直接排队即并行; CPU run 全局单槽串行; `max_parallel_runs` (默认 0 = 不限) 可收紧总数. 面板三层呈现:

- **run 矩阵**: 状态条下方全宽矩阵, 每个 active run 一行: 对比勾选 / 状态+名称 (点击聚焦) / 占卡色 chip / step 进度 / 最新 train_loss / best val / mini sparkline. 快照按 `view=recent` 每 5s 轮询.
- **跨 run 对比**: 勾选 2-5 个 run 后中列切换为 overlay: 每 run 一色, train 实线 / val 点线, x 轴可切 step 或 epoch 对齐 (各 run 关键点并集, 缺失补 null); 下方对比表给出占卡/步数/耗时/latest loss/best val loss/best val acc. `Exit` 回到单 run 面板.
- **卡归属**: GPU 卡 owner chip 由 `runs[].devices` 推导, 颜色与矩阵/overlay 的 run 色一致 (共享 `run_colors.ts` palette), 点击 chip 聚焦该 run; 无 owner 的卡显示 `unassigned` (表示没有 run 占用, 不等同于利用率为 0).
- 无活跃 run 时矩阵折叠为单行说明, 并提示下方展示的是最近完成 run 的记录.
- 等候项显示当前排队位置; 只有历史和活跃进度足够时才显示分钟级预计开始时间, 非预约. Projects 的实验摘要可对比运行修订,最新/最佳指标和冻结参数差异.
- Projects 的模板编辑只修改已有模板允许的默认值. 可先做不写盘的 Validate; 保存时检测修订冲突, 不会改动已提交的 run.

## Run archive 与 Host signals 视图

侧栏四项均为真实视图 (不再是锚点):

- **Run archive**: 状态/模板过滤 + 名称或 id 搜索; 列头点击排序 (status/name/progress/submitted/duration, 再点反向); `RESULT` 列显示失败文本或 checkpoint 名; 行内 `Open` 回 Overview 并聚焦该 run. 已结束且有冻结工作流的本地 run 可用 `Rerun` 从头排队, 不加载旧 checkpoint. 远端条目只读, 不提供本地运行控制.
- **Host signals**: 主机详情. live 卡 CPU/内存/磁盘/进程/Disk IO/网络 (后两者速率后端一直采集, 此前未渲染); 历史曲线 CPU%, 内存%, 磁盘读写, 网络收发, 窗口 60s/5m/30m/6h, 来自新端点 `GET /api/system/host-history?window=` (复用 system_samples, 每字段降采样 240 点 + min/avg/max).

## Compare 工作区 (TensorBoard 式只读对比)

侧栏 `Compare` 视图是独立的实验对比工作区, 只读取已记录指标, 不写任何 run 状态:

- **run 选择器**: 全量 run (含 succeeded/failed), 搜索支持正则 (非法正则回退子串), 状态过滤, 勾选上限 8, 每 run 色 chip, Select visible / Clear. 首次进入预选最近 3 条有记录的成功 run; 选择按项目保存在 localStorage (`xdl.dashboard.compare.<project_id>`), 主动 Clear 后的空选择也会保留, 切换视图再回来不会重置; 侧栏 Compare 计数反映工作区当前选择.
- **tag 多选**: 所选 run `available_series` 并集, small-multiples 每 tag 一图; 默认 train_loss + val_loss.
- **曲线控制**: 平滑 slider 0-0.99 (debiased EMA, 原始淡线 + 平滑实线), x 轴 step / epoch / relative(s) / wall(绝对时间), y 对数开关; 每图 CSV 导出.
- **图例**: 每个 run 一项, 默认显示最新原始值, 悬停显示当前位置的原始值与 EMA, 点击同时切换该 run 的两条曲线.
- **对比表**: run × tag 的 last/best + 状态/占卡/步数/耗时.
- 表格设备列与 Archive 一致显示 `GPU 0` / `cpu`; 重名 run 在列表, 图例和表格中统一用 `name · 短id` 消歧.
- 数据复用 `GET /api/runs/:id/metrics?view=overview&series=` (服务端每序列 800 点降采样); `MetricPoint` 带 `created_at` 供时间轴; 客户端按 run+tags 缓存快照, 勾选变化只补缺失.
- Overview 矩阵勾选的 inline overlay 保留为快速一瞥, 其 `Workspace` 按钮携带勾选进入工作区.
- `Ctrl/Cmd+K` 打开命令面板; 矩阵聚焦时 `j/k` 切换行. Compare 中用 Tab 和 Space 勾选, Enter 跳到图表. 正在输入或使用输入法时保留原生键盘行为.
- 可在服务配置中添加 `peers: [{name, url}]`, 将其他 Dashboard 默认项目的 run 加入 Archive 和 Compare. URL 只允许 HTTP(S) origin. 配置可信 peer; 带来源标记, 仅转发列表和指标读取, 不转发训练控制.

## TensorBoard tfevents 第二记录源

Compare 工作区左栏可切换记录源 `native / tfevents`. tfevents 模式输入 logdir (须在 config `tb_roots` 白名单内, 默认空 = 禁用) 后 Load: logdir 子目录按 TB 惯例视为 run, 纯 Go 只读解析 TFRecord 帧 + protobuf Event (CRC32C 校验, 支持 TB1 simple_value 与 TB2 tensor scalars), 不依赖 tensorboard 包, 不写任何训练记录. 每 tag 降采样 800 点; 解析结果按 logdir 最新 mtime 内存缓存. pseudo-run 的 `started_at` 取最早 wall_time, 故 relative 轴可用; 平滑/轴/对数/CSV/对比表与 native 完全复用, 可与 XDL 原生 run 同图对比 (分别切换源勾选).

- `GET /api/tb/runs?dir=` - run 名 + tags + 采样计数.
- `GET /api/tb/snapshot?dir=&runs=&tags=` - trends (sample_kind=legacy, created_at=wall_time).
- 选中 tfevents run 后可在 Compare 查看标准 TensorBoard PNG/JPEG 图像预览, 包括仅有图像的 run. 索引超限时显示截断提示; histogram 不在支持范围.

## 记录写入性能

基线问题: 每个 metrics 事件在 Go 侧两次 fsync commit (事件 tx + 进度 UPDATE), 每条普通 log 行一次 commit, SQLite `synchronous` 默认 FULL, Python EventSink 每事件 flush 一次 pipe. 优化后:

- SQLite pragmas: WAL + `synchronous=NORMAL` (应用崩溃不丢已提交事务), `cache_size=64MB`, `temp_store=MEMORY`, `journal_size_limit=64MB`, `wal_autocheckpoint=10000` (摊薄 checkpoint);
- unreliable 事件 (batch metrics / log) 走批事务: <=256 条或 <=50ms 单 tx 落盘, run 进度折进同 tx (MAX 单调语义不变), 落盘后按序 SSE; 批失败回退逐条写;
- reliable 事件 (run_state / train_epoch_end / validation_epoch_end / artifact / worker_exit) 保持立即 commit + 立即 SSE, 面板时延界不变;
- Python EventSink 一次 drain 最多 256 行单次 flush, 协议不变;
- 驱动在 Linux/macOS 且 `CGO_ENABLED=1` 时使用 mattn/go-sqlite3 (cgo, C 速度), Windows 或 `CGO_ENABLED=0` 构建时使用 modernc.org/sqlite 纯 Go 驱动. 早期用 modernc 纯 Go 驱动时逐语句 prepare/exec 约 15-40 µs, 是写路径主成本; 换驱动后简单语句回到微秒级. 注意 cgo 意味着交叉编译需目标平台 C 工具链, 纯 Go 路径则不需要;
- events / metric_samples / rollup 的 INSERT 与 UPDATE 均为 Store 级缓存 prepared statement, 事务内 `tx.StmtContext` 每事务绑定一次, 避免逐语句 prepare.

store 层 bench (本机, durable commit): 单条 `RecordEvent` ~160 µs/事件; 64 条批 ~22 µs/事件; 256 条批 + rollup 维护 ~9.9 µs/事件. 批成本主项是每批一次 WAL commit fsync, 故批越大越摊薄; 50ms 窗口保证时延界. 早期文档曾写 "批 ~0.66 µs/事件", 系把 bench 的 ns/op (实为每事件) 误读为每批, 已纠正.

训练侧配套 (xdl RecordBus, 见 xdl/trainer/README): `CoreModel.log` 不再逐指标 `.item()` (GPU sync), batch 边界一次物化; 控制台改总线渲染器限频单行 (loguru enqueue ~121 µs/条 退役); TB/W&B 为总线异步导出适配器. `bus.publish` ~1 µs/条.

## 阶段 2: rollup 预聚合, 记录导出与 RecordSource 契约

- `metric_rollup` 三级固定桶 (64 / 1024 / 16384 step), 写路径批内 Go 聚合后每桶一条 SELECT+INSERT/UPDATE 增量合并 (count/sum 累加, min/max 带真实 min_step/max_step, last 取更新 step). 读 overview 时选最小满足 <=1600 桶的级, 扫描量与原始历史长度无关: 300k step 历史 overview ~1.0 ms (旧全扫降采样在 120k 行时已 ~96 ms 且随历史线性涨). 端点取原始首末样本 (索引 LIMIT 1), 极值点带真实 step, 包络语义与 raw 路径一致;
- 预聚合上线前的旧 run 首次 overview 读取时一次性回填 (`ensureRollup`), 与活写并发安全 (冲突仅在回填行 step 更新时覆盖);
- `GET /api/runs/{id}/export/tfevents` - 把 run 标量记录流式导出为 tfevents (TFRecord 帧 + masked CRC32C, Event protobuf 与 TB 约定一致), 供 TensorBoard 等外部工具回读; 面板只读记录, 导出是单向桥. 尾帧不完整被读侧容忍 (活写友好), 中部 CRC 损坏报错;
- `RecordSource` 接口 (internal/api/recordsource.go) 统一 native (SQLite) 与 tfevents 两个只读记录源: `Series()` + `Trends(keys, from, to, maxPoints)`, 上层视图只依赖契约; 两实现均有单测与导出往返测试.

## 日间与夜间主题

顶栏的 Sun/Moon 按钮在日间 (暖纸色) 与夜间 (石墨色) 主题间切换, Overview 与 Workflow editor 共用同一套主题 token, 图表轴色与序列配色随主题重建. 选择保存在浏览器 localStorage (`xdl-dashboard-theme`), 未手动选择时跟随系统 `prefers-color-scheme`; `index.html` 的内联脚本在首帧前应用主题, 避免闪烁.

## 中英文切换

顶栏主题按钮旁的 `中 / EN` 按钮切换整个面板的界面语言, 选择保存在浏览器 localStorage (`xdl-dashboard-language`); 未手动选择时跟随浏览器语言 (`zh` 开头默认中文, 其余默认英文). 切换即时生效并更新 `<html lang>`.

导航, Overview, 训练脚本, Projects, Compare, Run archive, Host signals 以及项目/运行/目录对话框使用同一套文案. 脚本分析的后端协议键保持中文不变, 展示层在英文界面下翻译标签与 AST 节点名称; 内置模板名称和字段标签在英文界面下映射为英文, 未知模板保持服务端原始文案. Run 名称, worker 日志, 指标 tag, 路径和错误原文属于运行数据, 不做翻译.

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

工具栏可撤销,重做最近 100 步 (Ctrl/Cmd+Z, Ctrl/Cmd+Shift+Z). 节点拖动和 `自动布局` 各记为一步. 页面刷新后保留当前草稿, 不保留撤销历史.

### 选择组件和查看端口

点选装配图节点,在检查器的 `组件 target` 下拉框选择组件.已知不可用的候选项会标注并禁用,草稿中的当前组件会保留,方便切换修复.展开 `Python 构造参数` 可查看签名,目录字段可编辑,`输入端口` 和 `输出端口` 用于查看连线.组件信息加载失败时仍可编辑目录字段并查看端口.

[组件注册联动验收](../docs/md/usage/dashboard-workflow-registry-acceptance.md) 提供自动测试和浏览器复现步骤.

### 装配训练回调

1. 在 `装配图 > 节点库 > 运行` 添加 `训练回调`, 选择 `Timer` 或 `LearningRateMonitor`.
2. 将 `训练循环` 的 `run` 输出直接接到回调的 `run` 输入. 同一个训练循环可以连接这两个回调, 每个 target 添加一次.
3. 打开 `详细日志`, 即可在 Worker log 中查看 `Timer` 的训练耗时摘要或 `LearningRateMonitor` 的学习率. 学习率默认在每轮开始时记录, 也可选择 `step` 以按批次采样.

两个执行 profile 都通过 Trainer 生命周期调用回调. 浏览器装配和单进程 CPU / 单 GPU 的测试结果见[训练回调验收](../docs/md/usage/dashboard-workflow-callback-acceptance.md).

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

### 项目与实验工作台

`Projects` 视图把一次训练拆成 `Project -> Experiment -> Run` 三层:

- **项目目录**保存脚本, 模型定义, 工作流, 实验配置和笔记. 项目根只写可移植描述 `xdl.project.yaml`, 不写本机绝对路径. 描述文件可选声明 `python_paths` (项目根内相对目录列表) 与 `bootstrap_imports` (点分 Python 模块名列表): runner 在启动 worker 前把 `python_paths` 解析为绝对路径并置于 `PYTHONPATH` 最前, worker 在 `setup_from_yaml`, workflow 编译与预检以及脚本执行前导入 `bootstrap_imports` 以触发自定义组件注册. 相对路径不允许 `..` 或指向项目根外; 缺失描述文件时行为与旧项目一致.
- 项目也可显式启用训练后评估. 仅在训练成功后执行, 命令是参数数组而不是 shell 字符串; 非零退出或超时会将整个 run 标记为失败. 命令在项目根运行, `XDL_RUN_DIR` 指向当前运行目录, `XDL_REPORT_DIR` 指向该目录的 `reports/`. 把评估代码视为可信项目代码, 不要对不可信项目启用.

```yaml
post_run_evaluation:
  enabled: true
  command: [python, scripts/evaluate.py, --split, test]
  timeout_seconds: 1800
```

`enabled` 默认是 `false`; `timeout_seconds` 范围为 1 到 86400, 缺省 1800. 评估命令应将 UTF-8 Markdown/JSON 报告写入 `XDL_REPORT_DIR` 顶层, 以供 `Artifacts` 自动发现. 推荐写 `reports/metrics.json` 保存顶层数值指标, Dashboard 会以结构化表格呈现; 命令输出另存为 run 根目录的 `post_run_evaluation.log`.
- **产物目录**独立绑定, 保存权重, checkpoint, 日志, 运行快照和预测结果. 运行目录为 `<产物根>/<experiment_id>/<run_id>`.
- **实验**保存图, 目的, 笔记和修订; 每次排队由服务端冻结 workflow 快照, 修改脚本或节点不会改变历史运行.
- **默认项目**在旧库迁移时自动创建, 历史 run/workflow 归属 `project_id=default`. 不带作用域参数的旧接口只读写该默认项目.
- **文件树**: 工作台固定为视口内高度, 三栏各自内部滚动; 文件树只显示顶层项, 点击目录逐级展开/折叠, 可一键 collapse all. 脚本下拉框和文件树共用同一套生成目录过滤规则.

目录选择器只列出 `allowed_roots` 内的目录. 配置为空时使用平台默认值: Linux/macOS 为当前用户 HOME, `/mnt` 与 `/tmp`; Windows 为本机固定磁盘和可移动磁盘的盘符根 (如 `C:\`, `D:\`) 以及当前用户 HOME, 网络映射盘不默认开放. Windows 启动时若 `allowed_roots` 为空会在日志打印实际使用的默认根; 显式配置后以配置为准 (相对路径按配置文件所在目录解析). 项目目录与产物目录不能相同, 不能互相嵌套, 也不能与其他项目的根重叠; 预检与真正写入都会再次校验.

```json
{
  "allowed_roots": ["/mnt", "/root/workspace", "/tmp"]
}
```

Windows 示例:

```json
{
  "allowed_roots": ["D:\\projects", "E:\\datasets"]
}
```

主要文件布局:

```text
<项目根>/xdl.project.yaml
<项目根>/experiments/<experiment_id>/
  experiment.yaml  workflow.json  notes.md  exports/<revision>/
<产物根>/<experiment_id>/<run_id>/
  manifest.json  workflow.json  config.yaml  snapshot/
  logs/  checkpoints/  previews/  metrics/  weights/  reports/  xdl_summary.json
```

运行结束会写 `xdl_summary.json`, 用于在数据库丢失后从磁盘重建索引. `xdl_summary.json` 是 Dashboard 的保留文件名, 用户脚本或回调不应写入或改写它; 需要额外摘要时请使用其他文件名. `POST /api/projects/:id/rescan` 同时兼容旧运行目录里的 `summary.json` (同一目录两者都存在时优先读取 `xdl_summary.json`), 只插入已结束运行, 不创建可执行队列任务, 重复扫描幂等.

前端草稿按项目与实验隔离 (`xdl.dashboard.workflow.v3.<project>.<experiment>`), 旧单键草稿只迁移到默认项目. 切换项目不会停止另一个项目的训练; 调度器仍使用全局 CPU/GPU 互斥.

初步验收步骤与结果见 [dashboard-project-acceptance.md](../docs/md/usage/dashboard-project-acceptance.md).

项目工作台浏览器验收 (需要已构建前端与 Chromium):

```bash
(cd dashboard/backend && \
  XDL_DASHBOARD_E2E_PYTHON="$(command -v python)" \
  XDL_DASHBOARD_VISUALIZATION_BROWSER=1 \
  XDL_VIS_CHROMIUM="/path/to/chrome" \
  go test ./internal/api -run '^TestProjectBrowser$' -count=1 -v)
```

## API quick reference

- `GET /api/health`
- `GET /api/templates` 返回每个模板的 `revision`, 刷新失败时附带 `reload_error`. `POST /api/runs` 可传 `template_revision` 防止用旧表单提交.
- `POST /api/templates/:id/validate`, `PUT /api/templates/:id` (同源 loopback, `{revision, yaml}`)
- `GET /api/alerts?before=`, `GET /api/alerts/stream?after=` (项目/实验作用域)
- `GET /api/system`
- `GET /api/system/stream`
- `GET /api/system/gpu-history?window=60s|5m|30m|6h`
- `GET /api/system/host-history?window=60s|5m|30m|6h`
- `GET /api/tb/runs?dir=`, `GET /api/tb/snapshot?dir=&runs=&tags=` (dir 须在 tb_roots 内)
- `GET /api/tb/images?dir=&run=`, `GET /api/tb/image/:token`
- `GET /api/peers/runs`, `GET /api/peers/runs/:encoded-id/metrics?view=overview`
- `GET /api/runs`
- `POST /api/runs`
- `GET /api/runs/:id`
- `GET /api/runs/:id/metrics` (兼容), `?view=recent|overview` (类型化快照)
- `GET /api/runs/:id/export/tfevents` (标量记录流式导出为 tfevents)
- `GET /api/runs/:id/events`, `?tail=logs`
- `GET /api/runs/:id/logs/history?before=`, `GET /api/runs/:id/logs/raw`
- `GET /api/runs/:id/stream`, `?after=<snapshot_event_id>`
- `POST /api/runs/:id/actions/pause|resume|stop|checkpoint-pause|kill`
- `POST /api/runs/:id/actions/resume-from-checkpoint`
- `POST /api/runs/:id/actions/rerun` (从冻结工作流重跑, 不续训)
- `GET /api/runs/:id/artifacts`
- `GET /api/runs/:id/artifact/:path`
- `GET /api/runs/:id/report/:path` (仅 `reports/` 顶层 `*.md`/`*.json`, UTF-8, 最大 1 MiB)
- `DELETE /api/runs/:id/artifact/:path` (同源 loopback, 仅符合条件的检查点)
- `GET /api/workflows/catalog`
- `GET /api/projects`, `POST /api/projects`, `POST /api/projects/open`
- `GET|PATCH /api/projects/:id`, `POST /api/projects/:id/preflight`
- `GET /api/projects/:id/files?path=&content=1`
- `GET|POST /api/projects/:id/experiments`
- `GET|PUT /api/experiments/:id`, `POST /api/experiments/:id/copy`
- `GET|POST /api/experiments/:id/runs`, `POST /api/experiments/:id/export`
- `GET /api/experiments/:id/summary`
- `POST /api/projects/:id/rescan`, `GET /api/projects/:id/runs`, `GET /api/runs/search?project_ids=`
- `GET /api/directories?path=`, `POST /api/directories`
- `POST /api/workflows`
- `GET /api/workflows?limit=`
- `GET /api/workflows/:id`
- `POST /api/workflows/validate`
- `POST /api/workflows/import` (`source_format=json|yaml`, 可 `apply=true`)
- `POST /api/workflows/:id/runs`
- `POST /api/scripts/analyze`

项目作用域接口使用 `?project_id=<id>&experiment_id=<id>`; 缺省时 project_id 为 `default`. 运行/工作流/实验的详情接口在跨项目访问时返回 404, 列表,SSE,指标,产物与续训都遵守同一作用域.

所有 API 都只应通过 loopback/SSH tunnel 使用. SSE 支持 `Last-Event-ID` 重连回放.

工作流相关端点失败时, 错误响应在 `error` 之外额外带 `issues` 数组, 每项包含 `code`, `level`,
`message`, 可选 `path` / `node_id` / `edge_id`. 只有 `level: "error"` 会阻断创建与排队.
