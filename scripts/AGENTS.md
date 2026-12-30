# scripts - 仓库维护脚本目录

## 目录职责

- 存放安装,打包,检查,离线处理等仓库级脚本
- 支撑开发环境准备与日常维护任务
- 不存放个人实验入口,模型辅助脚本,系统盘制作脚本或 Agent 私人工具

## 当前内容

- `install.sh`:安装脚本
- `build_wheel.py`:自动构建 XDL wheel,默认输出到 `dist/`
- `check_dependency_config.py`:依赖配置检查
- `offline_bundle.py`:离线资源处理
- `normalize_punctuation.py`: 文档/注释标点归一化工具,将常见全角标点替换成半角标点
- `ci_check.py`: 本地一键门禁, 按 xdl-ci.yml 顺序跑 ruff format / ruff check / pyright / pytest; 解释器优先 `XDL_CI_PYTHON`, 其次 conda xdl 环境, pyright 自动带 `--pythonpath`
- `dashboard.sh`: Linux/WSL 下管理 Dashboard 主服务 (start/stop/restart/status), 等待 `/api/health` 就绪; 只管理 Go HTTP/队列主进程, 不影响训练 run
- `dashboard.ps1`: Windows PowerShell 5.1+ 下管理 Dashboard 主服务 (start/stop/restart/status), 等待 `/api/health` 就绪; 非托管平台, 不提供停机续跑; 环境变量 `XDL_DASHBOARD_CONFIG`, `XDL_DASHBOARD_BINARY`, `XDL_DASHBOARD_READY_TIMEOUT`
- `start_dashboard.sh`: Linux/WSL 前台非托管启动入口, 供开发手工排查

## 常用命令

```bash
python scripts/build_wheel.py
XDL_BUILD_CLEAN=1 python scripts/build_wheel.py
python scripts/ci_check.py
XDL_CI_SKIP_TESTS=1 python scripts/ci_check.py
XDL_PUNCT_CHECK=1 XDL_PUNCT_PATHS=docs/md/README.md python scripts/normalize_punctuation.py
XDL_PUNCT_PATHS=docs/md/README.md python scripts/normalize_punctuation.py
```

`build_wheel.py` 不使用命令行参数解析库,行为通过环境变量控制: `XDL_BUILD_OUT_DIR`,`XDL_BUILD_CLEAN`,`XDL_BUILD_CLEAN_DIST`,`XDL_BUILD_BACKEND`,`XDL_BUILD_CHECK`,`XDL_BUILD_DASHBOARD`. Dashboard wheel 仅支持 Linux x86_64 并需要 Node/pnpm,Go 和 cgo C 编译器.

`normalize_punctuation.py` 不使用命令行参数解析库,行为通过环境变量控制: `XDL_PUNCT_PATHS`,`XDL_PUNCT_CHECK`,`XDL_PUNCT_EXTS`. 改中文文档后优先对本次改动文件运行该工具,不要为了归一标点一次性重写大量历史文档.

`dashboard.ps1` 与 `dashboard.sh` 都不自动构建后端或前端; 需要先按 `dashboard/README.md` 的 Build 步骤生成二进制与前端产物. `restart` 会用 `go build` 重新构建后端, 构建失败时保留正在运行的服务.

## 修改约束

- Python 脚本继续遵守仓库约束:不要引入命令行参数解析库
- 脚本优先可重复执行,副作用要明确
- 涉及路径,权限,删除动作时先写清楚假设
- 与训练/推理强耦合的逻辑应留在对应目录,不要全部堆进 `scripts/`
- 与 XDL 仓库维护无关但仍有用的脚本优先放到 `tools/` 对应子目录

## 验证建议

- 改动 shell 脚本后至少检查关键路径与错误分支
- 改动 Python 脚本后补最小可运行说明
