# XDL Dashboard 独立训练与重启接管 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task.

**Goal:** Linux/WSL 上让 Go HTTP/队列服务真正退出, 已启动的训练不停; 新服务按原 run ID 恢复显示,设备占用和控制.

**Architecture:** `Go HTTP/队列服务 -> 每 run 独立会话中的 supervisor -> Python worker/launcher`. supervisor 持有 worker 管道, 将日志,事件,指标和终态写入 SQLite. 新服务从原数据库和 run 目录恢复, 不重新启动训练.

**Tech Stack:** Go, Linux 进程原语 (setsid/flock/pidfd), SQLite WAL, SSE, Bash, 现有 Python worker 协议.

---

状态: 已实现并验收 (R01–R09 通过, R11 单卡 GPU 补验通过; R10 缺多卡未验, 多卡不承诺停机续跑). 黑盒验收见 [Dashboard 停机续跑验收](../md/usage/dashboard-restart-acceptance.md).

落地文件:

- `dashboard/backend/internal/supervisor/` - 每 run 独立 supervisor (setsid + `/proc/self/exe supervise`), 恢复对账, run 级控制 socket.
- `dashboard/backend/internal/hostproc/` - `/proc` 启动 token, flock, pidfd 核验与信号, 仅子进程的 subreaper 回收.
- `dashboard/backend/internal/service/` - 主服务实例互斥, instance 身份文件, `status`/`stop` 子命令.
- `dashboard/backend/internal/store/run_supervisor.go` + `schema.sql` - `run_supervisors` 表, 队列启动权, 终态与占用同事务提交, 调度目录查询.
- `dashboard/backend/internal/runner/managed.go` - 复用现有事件/指标链路, 等待管道与子进程全部退出后才提交终态.
- `dashboard/backend/internal/queue/manager.go` - 从持久占用恢复 CPU/GPU 与活跃视图, 重启不重拉, 控制序号从控制文件继续.
- `scripts/dashboard.sh` - `start|stop|restart|status`, 隔离配置与原子替换二进制.

## 架构决策

- **每 run 使用独立 supervisor.** 复用现有事件解析,指标入库,产物索引和进程回收, 不新增常驻全局服务. 只让 Python 脱离父进程不能保全原输出管道; 拆出全局调度 daemon 能在停机期间继续分发队列, 但本期不需要.
- **停机只影响管理面.** 已启动的 run 继续, 已暂停的保持暂停, 排队的不新启动. 主机遥测及 HTTP 暂时不可用; run 遥测按现有采样继续入库. 不覆盖宿主机关机,`wsl --shutdown`,systemd 停止整个 cgroup,训练进程自身故障及原生 Windows.
- **更新不用热更新.** 前端重新构建并刷新. Go 新版先构建到临时位置, 同文件系统原子替换后执行 `restart`. 保持同一数据库和输出根目录; 已运行的 supervisor 不加载新代码, 新旧版本必须兼容活跃进程的协议及数据库 schema. 不兼容时安排维护窗口.
- **首装先检查旧 run.** 旧版已启动任务不支持原地转换, 须先自然完成, 或由操作者选择现有 checkpoint 流程. 不根据裸 PID 猜测可接管或可重启.

## 任务 1: 独立启动和持久化终态

**落点:** `dashboard/backend/cmd/xdl-dashboard/main.go`, 新增 `dashboard/backend/internal/supervisor/`, 复用 `dashboard/backend/internal/runner/runner.go`, 更新 `dashboard/backend/internal/store/{store.go,schema.sql}`.

1. 先写 `TestWorkerSurvivesDashboardExit`: fake worker 写出 PID,递增 step 和 stdout; 中间 Dashboard 父进程退出后, 同一 PID 应在原库继续产生数据并提交终态. 运行 `go test ./internal/supervisor -run '^TestWorkerSurvivesDashboardExit$' -count=1` 验证旧模式不满足. 本文 Go 命令均在 `dashboard/backend` 执行.
2. 同一 Go 可执行文件增加内部 `supervise` 入口. supervisor 开独立会话, 不继承 Dashboard 或终端的输出管道, 自己持有 worker 的管道,等待及回收. worker/launcher 仍由现有 runner 构建, 不改训练入口.
3. 按 run 加独占锁, 用数据库条件更新取得启动权, 将锁 FD 交给 supervisor. 持久化协议版,run ID,启动代次,boot ID,supervisor/worker PID 与启动时间,进程组; 明确主进程崩溃在启动到身份发布之间的处理. 事件使用原始时间, 终态与最终事件提交后才释放已确认退出的进程占用. supervisor 失联且不能确认训练树已退出时保留占用并报告诊断, 不自动重拉.
4. 跑专题测试和 `go test ./internal/runner ./internal/store`. 覆盖最后一批事件,自然成功,异常退出,失败启动,身份交接窗口. 非 Linux 不得伪报支持.

## 任务 2: 同一 run 接回,设备占用和控制

**落点:** `dashboard/backend/internal/queue/{manager.go,manager_test.go}`, `dashboard/backend/internal/store/{store.go,store_test.go}`, `dashboard/backend/internal/supervisor/`.

1. 先写 `TestRecoverManagedRuns`: 超过 1,000 条历史仍能找出活跃任务; 同设备排队不能抢占; 离线完成后释放资源; 重启不重拉; 原已暂停保持暂停; 身份错配不发信号.
2. 查询所有调度相关记录及未释放的占用, 不沿用 UI 列表上限. `Recover` 在 HTTP ready 和 dispatch 前重建 CPU/GPU,并行数,待调度队列和活跃 PID 视图. 服务启动后继续对账 supervisor 写入的终态, 不依赖旧进程内的退出回调.
3. 控制文件沿用原子替换; 同一 run 序列化提交, 命令序号从持久化的最新命令继续. 强制终止经仅服务用户可访问,绑定 run/启动代次的本地 supervisor 控制端, 由主管进程核验其子进程并终止当前训练树, 新 Dashboard 不直接信任数据库中的裸 PID/PGID.
4. 运行 `go test ./internal/queue ./internal/store ./internal/supervisor -count=1`. 验证重启前已有控制命令的 run, 重启后仍能暂停,继续,安全停止,保存 checkpoint 后结束和强制终止.

## 任务 3: 事件重连与运维脚本

**落点:** `dashboard/backend/internal/api/{server.go,run_stream.go,run_stream_test.go}`, `dashboard/backend/cmd/xdl-dashboard/`, `scripts/{dashboard.sh,start_dashboard.sh}`.

1. 先写独立 SQLite 写连接的 SSE 测试. 两个 run 事件流在没有主服务进程内 hub 通知时仍更新; 按 SQLite 事件 ID 补读, 或使用已有的快照重同步, 不另造事件链路.
2. 主服务按同一数据库互斥. stop 通过 pidfd 固定进程后再核验托管身份, 只给主进程发送 `SIGTERM`. 不按进程名,端口,进程组或裸 PID 杀进程. 停机先冻结新调度,完成或明确交接已开始的启动, 然后关闭 SSE/HTTP 并退出. 旧进程未退出或身份不明时不启动第二个实例.
3. 提供 `bash scripts/dashboard.sh {start|stop|restart|status}` 及 `XDL_DASHBOARD_CONFIG` 隔离入口. `start` 等待 readiness 或报告日志位置, `stop` 对已停止状态幂等. 保留以前的前台启动入口, 并明确区分脚本托管与非托管实例. 测试重复启动,冲突端口,错误配置,陈旧 PID 和无关进程不被触碰.
4. 运行 `bash -n scripts/dashboard.sh scripts/start_dashboard.sh` 和 `go test ./internal/api -run 'Test.*(RunStream|ExternalWriter)' -count=1`.

## 任务 4: 隔离端到端与交付

**落点:** 新增 `dashboard/backend/cmd/xdl-dashboard/restart_linux_test.go`; 更新 `dashboard/README.md`,[验收文档](../md/usage/dashboard-restart-acceptance.md)及相关架构契约.

1. 临时构建真实 Go 二进制, 用独立端口/数据库/输出目录执行 `TestDashboardRestartReattachesRun` 等场景. 用 fixture 屏障和有截止时间的轮询断言 PID,生存标识,指标和队列, 不以固定 sleep 代替断言. 再在隔离环境跑真实 CPU 训练; 有 CUDA 时补跑分布式 launcher.
2. 运行 `go test ./...`,`go test -race ./internal/{queue,runner,supervisor}` 和 shell 语法检查; 若有 Preact 修改再跑前端测试和构建. 对结构变化刷新 `xdl` 知识图谱, 不可用时记录原因.
3. 将实测环境,命令,证据和未验项写回验收文档. 不触碰现用服务,数据库,日志和生产 run; fake worker 的通过结果不能代替真实训练验收.
