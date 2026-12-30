# Dashboard 停机续跑验收

本页定义如何证明 Go Dashboard 真停,训练没停,重启接回同一 run. 当前状态: 已实现; 复审发现 R09 未通过, 已修复并按本页复验 (R01–R09); 单卡 GPU 真实训练补验 (R11) 通过; R10 因没有多卡机器未验, 仅用无 GPU 的 launcher 代理用例覆盖了进程树语义, 见"多 GPU 待验". 承诺范围见"支持范围". 设计和实现步骤见 [实施计划](../../plans/2026-11-29-dashboard-restart.md), 操作入口见 [dashboard/README.md](../../../dashboard/README.md).

## 结论摘要

- `stop` 只结束 Go HTTP/队列主进程, 已交付给 supervisor 的训练进程继续; `start` 从同一 SQLite 接回原 run ID 的指标, 设备占用和控制, 不新建 run, 不重拉训练.
- 实测中主进程退出后同一 worker 的内核启动 token 不变, step 从 460 推进到 604; 重启后同一 worker PID 继续被调度, 控制序号从 2 继续到 4.
- 停机窗口内自然结束的训练被记录为真实终态 (`succeeded`, step 46875), 没有被标成 `interrupted`, 也没有重跑.
- 主服务被 `SIGKILL` 后 worker 仍推进 (566 -> 817), 新服务按原身份接回并恢复控制; 该轮用测试 worker, 未重复真实训练.
- 单卡 GPU 真实训练 (devices=[0], worker 出现在 `nvidia-smi --query-compute-apps`, `CUDA_VISIBLE_DEVICES=0`) 同样通过: 停机后 step 167 -> 300, 重启接回同一 worker (114182/5921611), `pause/resume` 生效, 安全停止后 `released=1` 且 GPU 占用已收回.

## 支持范围 (承诺边界)

停机续跑只对下表"已验"的路径承诺, 其余路径不承诺:

| 路径 | 状态 | 证据 |
| --- | --- | --- |
| CPU 单进程真实训练 | 已验, 承诺 | R01/R02: 真实 `synthetic-classification` worker, 停机窗口 step 继续推进, 离线完成的 run 保持真实终态. |
| 单 GPU 单进程真实训练 (`devices` 只有一个, `launcher=none`) | 已验, 承诺 | R11: worker 出现在 `nvidia-smi --query-compute-apps` 且 `CUDA_VISIBLE_DEVICES=0`; 停机后 step 167 -> 300, 重启接回同一 worker, 安全停止后 GPU 占用收回. |
| 多卡 `torchrun`/`accelerate` 真实多 rank 训练 | 未验, **不承诺** | 本机只有 1 张 GPU (`nvidia-smi` 仅 `index 0`); 仅有 launcher 进程树代理用例, 不覆盖 CUDA/NCCL, 见"多 GPU 待验". |
| 原生 Windows | 非托管启动与 `scripts/dashboard.ps1` 管理已实现, 未承诺续跑 | `TestDashboardPowerShellLifecycle` 在原生 Windows 实跑 start/status/restart/stop; 托管需要 Linux 进程原语. |

未经上表验收的组合 (例如多卡,多机,容器内被整体重启) 不应对外宣称支持停机续跑; 需要时先按"多 GPU 待验"的步骤补验再更新本表.

## 复审修复记录

首轮交付后的独立复审提出 3 个问题, 均已修复并补了针对性回归:

| 问题 | 修复 | 回归 |
| --- | --- | --- |
| P1 训练子进程仍存活时释放了设备占用: 恢复逻辑只核验 supervisor 与 worker 根进程, 根进程退出即标 `interrupted` 并 `released=1`, 同槽位排队 run 随即启动 | 释放前先按 worker 进程组, supervisor 会话, 以及继承的 `XDL_DASHBOARD_MANIFEST` 环境标记判断整棵训练树; 命中任一项即保留占用并写诊断, 只有都查不到才提交 `interrupted` | `TestDescendantKeepsReservation`: 用 `setsid` 造出脱离会话, 关闭 run 锁, 只带环境标记的后代, 杀掉根进程后占用仍保留, 后代退出后才释放 (旧逻辑下该用例失败) |
| P1 启动脚本探测 `/health` 而真实端点是 `/api/health`: 缺前端产物时 `start` 超时报错, 后端其实 ready | 脚本改为轮询 `/api/health` 并校验 `"ready":true`; 新增 `XDL_DASHBOARD_BINARY` 供测试与自定义构建产物 | `TestDashboardScriptLifecycle`: 用真实 `scripts/dashboard.sh` 在无前端产物的隔离配置下 `start/status/start/restart/stop`, 旧脚本下该用例超时失败 |
| P2 原生 Windows 无法启动 Dashboard: 非 Linux 的实例互斥直接返回不支持, 主入口随即退出 | 非 Linux 用进程创建时间做尽力而为的单实例身份, 主入口降级为非托管模式并打印告警; 托管记录在无进程原语的平台标记 `interrupted` 并释放, 不伪造接管 | `GOOS=windows`/`GOOS=darwin` 交叉编译通过; `TestRecoverWithoutSupervisionMarksManagedRuns` 覆盖无托管恢复; 原生 Windows 运行未实跑 |

## 环境和隔离

- 环境: Linux 6.18.58.1-microsoft-standard-WSL2, go1.27.1, Python 3.12.12 / torch 2.14.0+cu130 (CPU run), 二进制为本次 `go build ./cmd/xdl-dashboard` 产物.
- 隔离: 专用配置 `/tmp/xdl-restart/verify.json`, 专用 SQLite `/tmp/xdl-restart/db/dashboard.sqlite`, 输出根 `/tmp/xdl-restart/runs`, 回环端口 `127.0.0.1:18965`; 未触碰现用服务, 数据库和已有训练.
- 真实 run 使用内置 CPU 模板 `synthetic-classification` (合成数据分类), 通过 `POST /api/runs` 提交, 训练进程是真实 XDL worker, 不是假 worker.

```bash
export XDL_DASHBOARD_CONFIG=/tmp/xdl-restart/verify.json
bash scripts/dashboard.sh start
bash scripts/dashboard.sh status
bash scripts/dashboard.sh stop
bash scripts/dashboard.sh restart
```

## 主路径: 停止后端, 确认训练仍在推进

1. **停之前:** 记录 Go 主进程 PID,run ID,worker PID 与启动 token, 输出目录, 最高 step 和最后事件 ID. 实测 (复审修复后复验): main=82670, run=`d5fb2e8bb237198e6ed1fd8988318499`, worker=82708 (start token 1844551), step=290, 事件 ID=321.
2. **停之中:** `stop` 返回 0 后, instance 文件被清除, `18965` 端口 HTTP 请求失败; 主进程身份消失. 两次只读观测 step 290 -> 512, worker PID 与 start token 全程不变.
3. **重启后:** 新主进程 83115 启动, 运行记录仍是原 run ID, 输出目录未变, worker=82708 且未新建 run; 停机窗口内入库事件 256 条 (游标 321 -> 577). 重启后 UI 的 SSE 按 SQLite 事件 ID 补读, 不需要另外的事件链路.
4. **重新控制:** 重启后 `pause -> resume` 成功, 控制序号 2 -> 4, resume 后 step 822 -> 941; `stop` 走安全停止, 终态 `stopped` step=1082, `run_supervisors.released=1`.

## 回归矩阵

| ID | 场景 | 通过条件及证据 | 结果 |
| --- | --- | --- | --- |
| R01 | 真实 CPU run 停机续跑 | 旧主 PID 82670 退出且端口不通; 同 run, 同 worker (82708/1844551) 在离线时 step 290 -> 512; 重启后 main 83115 接回并恢复控制. | 通过 |
| R02 | 主服务停机时训练完成或报错 | run `3faed609cf448372a7075f0ec1e033f7` 停机前 step 32, 离线期间完成到 step 46875, 窗口内入库 46842 条事件; 重启后仍显示 `succeeded`, 未 `interrupted`, 未重跑, run 总数不变. | 通过 |
| R03 | 原有 CPU/GPU 占用和待调度任务 | `TestRecoverManagedRuns`: 1,005 条历史下仍恢复活跃 run; 设备 0 被原 run 持有, 排队 run 不抢占; 已暂停 run 重启后仍 `paused`. | 通过 (单卡环境) |
| R04 | 主服务被强制退出; 启动交接窗口中退出 | 对 main=60394 执行 `SIGKILL`: worker 60454 (start 1710203) 继续, step 566 -> 817; 新服务按原 worker 接回 (step 881), 强制终止后 `killed` 且 `released=1`. `TestInterruptedHandoffIsReported` 覆盖发布身份前的交接; `TestIdentityMismatchIsNotSignaled` 覆盖身份错配不发送信号. | 通过 |
| R05 | 暂停态和各类控制 | 停机前后 `pause -> resume` 均生效, 序号 2 -> 4 从持久控制文件继续; 安全停止写入终态并释放占用; `TestControlSequenceContinuesAfterRestart` 覆盖序号与身份错配. | 通过 |
| R06 | 外部 SQLite 写入与 SSE | supervisor 独立写库, 主服务无本地 hub 通知时事件流仍更新 (复审复验游标 321 -> 577, 窗口内 256 条); `TestRunStreamReplayFromSnapshot` 覆盖按游标补读与 `resync_required` 后快照重同步, 无重复或回退. | 通过 |
| R07 | 脚本和身份安全 | 重复 `start` 返回 "already running" 不启动第二实例; 重复 `stop` 幂等; 伪造 instance 文件时 `stop` 返回非 0 并报 "refusing to signal", `status` 报 stale; `start` 以 `/api/health` 的 `ready` 判定就绪, 缺前端产物也能启动. | 通过 |
| R08 | 兼容更新 `restart` | `restart` 打印二进制替换时间; main 36657 -> 54176, 同一 worker 53138 (start 1698276) 继续, step 64 -> 2168; 构建失败时提前返回且不动旧服务. | 通过 |
| R09 | 旧版 run 与脱管 | 首轮复审未通过: 根进程退出但训练后代仍存活时被误判为结束并释放占用. 修复后只有 supervisor, worker 与其后代全部退出才标记 `interrupted` 并释放; 失联且训练树仍在时保留占用并写诊断; 无 supervisor 记录的旧 run 标记 `interrupted`; 无进程原语平台标记 `interrupted` 而非伪造接管. | 通过 (修复后) |
| R10 | 多 GPU 与分布式 launcher | 需要 >=2 张 GPU 和真实 `torchrun`/`accelerate`. 当前环境只有 1 张 RTX 4070 Ti SUPER, 无法构造多 rank 的真实训练; 无 GPU 代理用例只覆盖进程树语义 (见下节). | 未验 (环境受限) |
| R11 | 单卡 GPU 真实训练停机续跑 | run `1abc9700854ba790a052f11243810611`, `devices=[0]`; worker 114182 (start 5921611) 出现在 `nvidia-smi --query-compute-apps`, 环境 `CUDA_VISIBLE_DEVICES=0`; 停机后 step 167 -> 300, 重启 main 114132 -> 114448 接回同一 worker 且 `released=0`, 重启后 `pause/resume` 生效, 安全停止后 `released=1`,worker 进程消失. | 通过 |

## 多 GPU 待验 (R10)

本机只有一张 GPU (`nvidia-smi` 仅 `index 0`), 无法验证多 rank; 以下内容尚未执行, 不得据此签字.

已用无 GPU 用例覆盖同一套 supervisor 机制 (代理, 不能替代真实多卡):

| 用例 | 覆盖 | 不覆盖 |
| --- | --- | --- |
| `TestLauncherRankTreeKeepsReservation` | launcher 与 rank 同进程组; 强杀 supervisor 与 launcher 后 rank 仍在跑, 恢复对账时保留占用并写诊断; 按进程组终止后 (含 rank 的孙进程) 才释放并标 `interrupted`. | CUDA 设备可见性, NCCL 初始化, rank 与卡号对应关系. |
| `TestLauncherForceStopReclaimsRanks` | `torchrun` 拓扑下强制终止对整棵训练树生效: rank 无残留, 终态 `killed`, 占用释放. | 同上. |

拿到多卡机器后的复跑步骤 (未执行):

在隔离 Linux 环境先运行真实 CUDA/NCCL 自动用例. 用例占用物理设备 0 和 1, 请仅在两卡都空闲且可独占的机器上运行, 并指向支持 CUDA/NCCL 的 Python. 它使用小型 DDP 模型进行实际反传, 按 rank 记录 PID, 内核启动 token 和各自 step, 校验两卡映射, Dashboard 停机时两个 rank 都继续训练, 重启后同一 run 和 launcher 槽位被接回, 最后通过 API 强停并等待两个原 rank 退出和槽位回收. 该探针不代替下面的真实 XDL 模板, 安全停止或 `nvidia-smi` 验证.

```bash
export XDL_DASHBOARD_E2E_PYTHON=/absolute/path/to/cuda-env/bin/python
cd dashboard/backend
XDL_DASHBOARD_NCCL_LAUNCHER=torchrun go test ./cmd/xdl-dashboard -run '^TestDashboardNCCLMultiRankRestart$' -count=1 -v
XDL_DASHBOARD_NCCL_LAUNCHER=accelerate go test ./cmd/xdl-dashboard -run '^TestDashboardNCCLMultiRankRestart$' -count=1 -v
```

复跑记录须包含两种 launcher 的输出及以下真实模板证据; 只添加测试或未设置 opt-in 而跳过不算通过:

1. 用隔离配置 (专用库/输出目录/回环端口) 提交 `launcher=torchrun, devices=[0,1]` 的模板 run, 确认两个 rank 进程与 `CUDA_VISIBLE_DEVICES` 对应 `run.devices`.
2. 记录 main PID, run ID, supervisor/worker/rank PID 与启动 token, 以及每张卡的 `nvidia-smi --query-compute-apps`.
3. `bash scripts/dashboard.sh stop`, 确认两个 rank 与各自 GPU 显存在停机窗口内继续变化; 再 `start`, 确认原 run 接回且占用未被抢占.
4. 重启后对原 run 执行 `pause -> resume -> stop`, 并另起 run 验证强制终止后 rank 与显存都被回收.
5. 有 `accelerate` 时重复同一组步骤, 记录 launcher 差异.

## 自动回归入口

```bash
(cd dashboard/backend && go test ./...)
(cd dashboard/backend && go test -race ./internal/queue ./internal/runner ./internal/supervisor)
(cd dashboard/backend && go test ./cmd/xdl-dashboard -run '^TestDashboard(RestartReattachesRun|ScriptLifecycle)$' -count=1 -v)
(cd dashboard/backend && go test ./internal/supervisor -run '^TestDescendantKeepsReservation$' -count=1 -v)
bash -n scripts/dashboard.sh scripts/start_dashboard.sh
```

`TestDashboardRestartReattachesRun` 构建真实 Go 二进制, 用独立端口/数据库/输出目录验证: 主服务退出后同一 worker 继续, 重启接回原 run 与 worker 身份, 重启后 `pause`/`resume`/`kill` 均作用于目标 run, 且不产生新 run.

## 边界与未验项

- 不覆盖宿主机关机, `wsl --shutdown`, systemd 停止整个 cgroup, 训练进程自身故障, 以及原生 Windows (非 Linux 平台不提供停机续跑承诺).
- 旧版已启动且没有 supervisor 记录的活跃 run 不支持原地转换, 需让其自然结束或另行安排.
- 训练代码本身不支持热更新; `restart` 只更新 Go 主服务, 已运行的 supervisor 不加载新代码, 新旧版本必须兼容活跃进程协议与 schema.
- 停机期间的主机遥测和 UI 不可用, 属预期; 离线窗口只看 run 的 step, 事件与日志.
- 后代识别依赖进程组, 会话与继承的 run 环境标记; 若训练代码同时 setsid, setsid 后再清空环境变量并关闭继承 FD, 理论上可能漏判, 此时会误报"整棵树已退出". 该组合未在真实训练中出现.
- 原生 Windows 只保证 Dashboard 可启动与管理 (非托管模式), `scripts/dashboard.ps1` 提供 start/stop/restart/status 与 `/api/health` 就绪检查; `stop` 直接结束主进程, 无优雅退出与续跑. 由 `TestDashboardPowerShellLifecycle` 在原生 Windows 实跑.
- R10 未验: 当前只有单卡, 多 rank 的真实训练无法构造; 代理用例只证明进程树与占用语义, 不证明 CUDA/NCCL 行为, 因此多卡不承诺停机续跑.
- 承诺范围以"支持范围"表为准: 只有 CPU 单进程与单 GPU 单进程两条路径经过真实训练验收.
- 观测口径: 安全停止时 `runs.status` 会先由 worker 的 `worker_exit` 事件更新, `run_supervisors.released` 在 supervisor 提交终态后才置 1; 判定"已释放"必须等 `released`, 只看 status 会读到中间态.
- 本次未刷新 `xdl` 知识图谱: 当前会话没有 `index_repository` / `codebase-memory-mcp` 工具.
