# Dashboard 项目与实验工作台独立验收记录

日期: 2026-12-13  
范围: [项目工作台实施计划](../../../docs/superpowers/plans/2026-12-13-dashboard-project-workbench.md) M1-M5 的实现验收与修复后复验.
隔离环境: 临时 SQLite, 临时端口 `127.0.0.1:18765`, 临时项目/产物目录, 未接触用户现有 Dashboard 数据库或实验数据.

## 1. 环境

| 项 | 值 |
| --- | --- |
| OS | WSL2 Ubuntu 24.04 |
| Go | `/usr/local/go/bin/go` (go 1.27) |
| Python | `/root/miniconda/envs/xdl/bin/python` (3.12.12, 已安装 XDL/PyTorch/OmegaConf) |
| Node | v24.19.0, pnpm |
| 浏览器 | Playwright Chromium 1243, `/root/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome` |
| 前端 | `dashboard/frontend/dist/` 生产构建 |

## 2. 自动化命令与结果

```bash
go test -p 1 ./... -count=1
# dashboard/backend: 全部通过

python -m pytest dashboard/worker tests/workflow tests/config -q
# 通过 (含新增 import/export/analysis 用例)

pnpm --dir dashboard/frontend run test
# 11 files, 90 tests passed

pnpm --dir dashboard/frontend run build
# tsc + vite build 通过
```

定向验收:

```bash
(cd dashboard/backend && go test ./internal/projects -count=1)
(cd dashboard/backend && go test ./internal/api -count=1)
(cd dashboard/backend && go test ./internal/queue -count=1)
(cd dashboard/backend && go test ./internal/api -run 'TestProjectFileSymlinkEscapeRejected|TestApplyChanges' -count=1 -v)
(cd dashboard/backend && XDL_DASHBOARD_E2E_PYTHON=/root/miniconda/envs/xdl/bin/python \
  go test ./internal/api -run '^TestProjectE2E$' -count=1 -v)
```

浏览器验收:

```bash
(cd dashboard/backend && \
  XDL_DASHBOARD_E2E_PYTHON=/root/miniconda/envs/xdl/bin/python \
  XDL_DASHBOARD_VISUALIZATION_BROWSER=1 \
  XDL_VIS_CHROMIUM=/root/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome \
  go test ./internal/api -run '^TestProjectBrowser$' -count=1 -v)
```

输出: `PROJECT_BROWSER OK`. 截图保存在 `artifacts/project-workbench-visual/`:

- `V02-picker-dark-1440.png`
- `V01-workbench-dark-1440.png`
- `V05-experiment-runs-dark-1440.png`
- `V03-workflow-dark-1440.png`, `V03-workflow-light-1440.png`
- `V04-yaml-light-1440.png`
- `V06-1280.png`, `V06-768.png`, `V06-390.png`

## 3. 实机训练证据

服务使用 `dashboard/bin/xdl-dashboard -config /tmp/xdl-dash-e2e/config.json`, `max_parallel_runs=1`, 真实 CPU worker.

| 场景 | 结果 |
| --- | --- |
| A 项目标准图 S, 实验 Baseline | `succeeded`, 1 epoch, 4 steps; `xdl_summary.json`, 非空 checkpoint |
| B 项目 atomic 双层图 (num_samples=168, batch=8, max_epochs=4) | `succeeded`, 4 epochs, 64 steps, `config.max_epochs=4`, `total_train_steps=64`, `train/accuracy` 68 条, 5 个 checkpoint 目录 |
| 从 atomic epoch 1 checkpoint 续训 | 子 run `parent_run_id` 指向父 run, 终态 64 steps; 跨项目续训返回 404 |
| A 运行 atomic 时 B 排队 S | B 依次经历 `queued -> starting -> validating -> running`, A 运行期间 B 未 running; 两个项目输出目录互不混写 |
| C03 图 lr=0.001, YAML batch_size=8 | 应用后图 optimizer lr=0.001, trainer/dataloader batch_size=8; 实际运行 8 steps; 运行目录 `config.yaml` 同时含 `lr: 0.001` 与 `batch_size: 8` |
| 运行中停止并重启主服务 | 同一 run 继续训练到 64 steps, 状态序列无重复启动; supervisor 持有 worker |
| 模板任务与工作流任务的项目输出 | 模板 run 落在 `out/A/<run_id>`, 工作流 run 落在 `out/A/<experiment>/<run_id>`; 均不写默认项目 |
| 标准 Python 包 C06 | 复制到带空格目录, 从另一 cwd 运行, 退出码 0, 4 steps, 非空 checkpoint |
| DAG Python 包 C07 | 4 epochs, 64 steps, `train/accuracy`, 5 个 checkpoint |
| 展开式 Python 包 C08 | 入口显式 `optimizer.step()`/`loss.backward()`, 运行 4 steps 且参数更新 |

## 4. 用例状态

| 用例 | 状态 | 证据 |
| --- | --- | --- |
| P01 | 通过 | `TestMigrateLegacyRunsIntoDefaultProjectOnce`: 迁移两次仅一个默认项目, 原 ID/状态/哈希/路径一致 |
| P02 | 通过 | `TestCreateProjectWithChineseAndSpaces`, API 创建/目录/最近项目; 描述文件不含绝对路径 |
| P03 | 通过 | `TestPreflightRejectsRootConflicts`, `TestProjectCreateRejectsConflicts`: 相同/嵌套/软链/占用/未授权均拒绝 |
| P04 | 通过 | `TestOpenExistingDirectoryIsIdempotent`, `TestProjectOpenPreviewAndIdConflict`: 预览不改文件, 别名同 ID, 拷贝描述冲突 |
| P05 | 通过 | `TestPreflightFailureAndRetry`: 注入只读/磁盘不足, 失败无记录, 恢复后一次重试一条 |
| P06 | 通过 | `TestUpdateOutputRootKeepsOldBinding`: 旧产物根保留, 新根生效, 未挂载根不列出 |
| P07 | 通过 | API 作用域隔离测试 + 浏览器双标签页分别选择 A/B, 互不抢占; 延迟响应注入未单独复现 |
| E01 | 通过 | `TestExperimentsSaveRevisionAndFiles`: 文件/笔记/修订持久化, 重启服务可读 |
| E02 | 通过 | 草稿键按项目+实验隔离 (`project_scope.test.ts`); 浏览器在 A 改 lr=0.003, B 改 0.02, 切回 A 恢复 0.003 |
| E03 | 通过 | `TestExperimentsSaveRevisionAndFiles` 409 与当前修订; `TestCopyExperimentDoesNotInheritRuns` |
| E04 | 通过 | `TestProjectScopeIsolation`: workflow/run/SSE/metrics/artifacts/events 跨项目 404 |
| E05 | 通过 | `TestProjectFileViews`: Python/YAML/JSON/长路径/权重元数据/路径越界 |
| C01 | 通过 | `test_json_v1_converts_to_v2_with_positions_and_model_fanout` |
| C02 | 通过 | `test_atomic_roundtrip_keeps_topology_and_rejects_bad_fields` |
| C03 | 通过 | 实机: 图 lr=0.001, YAML batch=8, 8 steps, 运行 config 两项一致 |
| C04 | 通过 | `test_yaml_import_maps_transforms_loaders_and_scheduler`, `test_yaml_errors_are_located` |
| C05 | 通过 | API: atomic 图 YAML `available=false`; Python/JSON 导出可用 |
| C06 | 通过 | 实机运行标准包, 4 steps + checkpoint |
| C07 | 通过 | 实机运行 DAG 包, 4 epochs/64 steps + `train/accuracy` + checkpoint |
| C08 | 通过 | 实机运行展开式包, 4 steps, `optimizer.step()` 与 `loss.backward()` 在入口中 |
| C09 | 通过 | `test_standard_xdl_script_maps_trainer_and_config`: trainer L4-6 + 配置来源 |
| C10 | 通过 | `test_dynamic_script_is_never_executed_and_reports_lines`: 副作用 L4, 动态分支 L5, Adam lr L6, 无标记文件 |
| C11 | 通过 | `test_syntax_error_and_non_training_script`: 行列定位, `print(1)` 无训练组件 |
| C12 | 通过 | `TestApplyChangesRequiresMatchingSourceAndBeforeValues`: SHA 与 before 双重冲突检查, 只应用目标字段, 不改源文件; `TestProjectFileSymlinkEscapeRejected` 覆盖外部链接; 转换检查视图已接入"预览差异/应用差异/取消" |
| C13 | 通过 | `test_bindings_only_accept_registered_matching_components`: 已注册且类型匹配才解除阻断 |
| C14 | 通过 | `test_optimizer_alias_and_dynamic_lr_are_not_defaulted` |
| R01 | 通过 | 实机项目运行 S: 4 steps, workflow 快照/事件/终态一致 |
| R02 | 通过 | 实机 atomic: 4 epochs, 64 steps, max_epochs=4, accuracy, checkpoint |
| R03 | 通过 | 实机 A running 时 B queued, 释放后再启动; 输出按项目隔离 |
| R04 | 通过 | 实机 epoch 1 续训到 64 steps, 父 run 关联; 跨项目续训 404 |
| R05 | 通过 | 实机: 运行中优雅停止并重启服务后, 同一 run 继续到 64 steps, 无重复启动; 模板与工作流 run 均遵守项目产物根; 损坏 queued run 的 manifest 后 worker 报 `JSONDecodeError`, 状态 failed 且无成功徽标 |
| R06 | 通过 | `TestRerunUsesFrozenSnapshot`: 新 run 复用旧 workflow 与快照哈希 |
| R07 | 通过 | `TestProjectRescanIsIdempotentAndReadOnly`: 两次扫描仅一条, 缺失产物标记 |
| R08 | 通过 | `TestRunSearchScopesByProjectUnlessExplicit`: 默认 A, 显式 A+B 才跨项目 |
| V01 | 通过 | 浏览器: 顶栏项目/实验, 最近项目切换, 截图 |
| V02 | 通过 | 浏览器: ~600px 双目录对话框, 同根错误保留输入, 首个错误获得焦点 |
| V03 | 通过 | 浏览器: 选中节点/属性栏; target-首端口 10px, 端口行 22px; 深/浅截图 |
| V04 | 通过 | 浏览器: YAML 视图与实验修订同屏; Python/JSON/转换检查标签 |
| V05 | 通过 | 浏览器: 实验笔记与运行分区; 无运行时文字提示, 不画假曲线 |
| V06 | 通过 | 浏览器: 1280/768/390 无页面横向溢出; 窄屏实验下拉选择 |
| V07 | 通过 | 浏览器: 深浅主题, Esc 关闭项目对话框并恢复焦点 |

### 符号链接越界复验

首次复验发现 [脚本分析](</root/workspace/xdl/xdl/dashboard/backend/internal/api/conversion.go>) 与 [应用差异](</root/workspace/xdl/xdl/dashboard/backend/internal/api/conversion.go>) 只做词法路径包含检查, 项目内一个指向项目外文件的符号链接可以绕过检查. 已修复:

- 两个入口统一调用 `resolveProjectPath`: 先 `filepath.EvalSymlinks`, 再验证真实路径仍位于解析后的项目根内.
- 允许 `source` 覆盖尚不存在的文件, 但其父目录也必须解析到项目根内.
- 项目内指向项目外文件或目录的链接返回 `400 path_not_allowed`, worker 不会被调用, 既有实验不写入.

回归测试 `TestProjectFileSymlinkEscapeRejected` 覆盖脚本文件链接, 目录链接和 `apply-changes` 源文件链接, 并断言拒绝后实验 `revision` 与 `workflow_id` 不变; `TestApplyChangesRequiresMatchingSourceAndBeforeValues` 继续覆盖 SHA 与 before 冲突.

复验结果: `go test ./internal/api -run 'TestProjectFileSymlinkEscapeRejected|TestApplyChanges'` 通过, Go 全量测试与 Python/前端回归保持通过. 重新构建并重启 `http://127.0.0.1:8765/` 后, 项目内指向 `/etc/hosts` 的链接与绝对路径 `/etc/passwd` 均返回 `400 path_not_allowed`.

`ruff format --check dashboard/worker` 与 `ruff check` 已全部通过; 新增 Python 文件和两个既存格式差异文件均已格式化.

### 修复后独立复验

符号链接边界修复后再次执行了以下检查:

- `TestProjectFileSymlinkEscapeRejected` 和 `TestApplyChangesRequiresMatchingSourceAndBeforeValues` 通过.
- 两条进程树 supervisor 测试连续运行 10 次通过.
- `go test -p 1 ./... -count=1` 全部通过. 全量运行期间 supervisor 进程树测试出现过两次偶发时序失败 (一次并行 `TestLauncherRankTreeKeepsReservation` 清理阶段 `kill` 报错, 一次串行 `TestDescendantKeepsReservation` 身份校验诊断), 单独复跑各 10 次均通过, 全量重试亦通过; 判定为负载敏感的测试时序问题, 与产品代码和本次前端改动无关.
- Python 174 项测试通过.
- 前端 90 项测试通过, TypeScript 检查和 Vite 生产构建通过.
- 标准项目 E2E, atomic CPU E2E 和 Chromium `TestProjectBrowser` 均通过.

本次复验没有修改用户数据库,现有项目目录或运行中的生产服务. 这些结果支持发布前放行, 但不改变下一节列出的环境和视觉覆盖限制.

### 端子拖拽连线修复

用户反馈拖动端子无法建立连线. 浏览器复现确认连线逻辑本身可用, 但落点判定只接受精确命中 11px 端口圆点: 落在端口名称上或偏差十几像素都会静默失败, 且在画布外释放会让待连接状态卡住. 已修复:

- 落点接受整个输入端口行 (含端口名称), 并对 24px 内最近的输入端口圆点就近吸附.
- 未命中任何输入端口时给出 "未连接" 提示; 在源端口上原地点击静默取消.
- pointerup 改为 window 级监听, 在侧栏, 导航或视口外释放也会正确结束或取消待连接状态.
- 端口与节点补充 `touch-action: none`, 避免触屏拖拽被浏览器滚动抢占.

回归: `project_browser.py` 新增 C-link 场景, 删边后分别拖到端口名称和偏差 14px 落点重建连线, 随 `TestProjectBrowser` 通过. 前端 90 项单测与串行全量 Go 测试保持通过.

已知交互限制: 预检详情面板默认展开, 删边后错误条目增多会把画布向下推约 125px; 自动化脚本需在删边后重新测量端口坐标. 该布局行为是既有设计, 本次未改动.

## 5. 已知限制

- 41 个正式用例的验收已全部通过; 其中 R05 的 worker 失败通过损坏已排队 run 的 manifest 确定性触发, 不是随机故障.
- E02 已用 `project_scope.test.ts` 验证草稿键隔离, 浏览器脚本覆盖 A/B 两边改 lr 后切回恢复; P07 的 2 秒延迟响应注入未单独复现.
- 浏览器视觉用例覆盖桌面与三种响应尺寸的核心场景; 125%/150% 缩放和像素级连线端点量测未纳入本轮.
- 真机 Windows 盘挂载 (`/mnt/<drive>`) 不在本轮自动测试范围; 目录选择器只列出实际存在的允许根.
- 本轮只启动隔离测试服务, 未修改现有 `dashboard/config.json`, 用户数据库与实验目录保持原样.

## 6. 复现提示

1. 按 `dashboard/README.md` 构建前端与后端.
2. 使用临时数据库与临时端口启动服务 (`allowed_roots` 指向临时目录).
3. 运行第 2 节自动命令; 浏览器命令需要 `XDL_VIS_CHROMIUM` 指向 Chromium 可执行文件.
4. 真实训练证据来自 `/tmp/xdl-dash-e2e` (临时), 不写入仓库; 截图在 `artifacts/project-workbench-visual/`.
