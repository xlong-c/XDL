# Dashboard 工作流组件注册联动验收

本页记录组件选择器的行为,复现步骤和验收结果.接口和目录约束见 [工作流 IR](../architecture/dashboard-workflow-ir.md#组件选择器与-python-签名).

## 手动验收

1. 使用新版 Dashboard 打开 `Workflow editor`,选择装配图中的模型节点.
2. 将 `组件 target` 切换为 `ResNet-18 · 注册组件`.展开 `Python 构造参数`,应看到 `num_classes: int` 和 Python 默认值 `1000`.目录表单中可编辑的 `类别数` 默认值为 `10`.
3. 在 `输出端口` 检查 `module` 的端口类型及下游连接数.切换模型组件后应继续显示该端口.
4. 在浏览器网络工具中拦截 `GET /api/workflows/components`,刷新后打开草稿中的模型节点.应保留当前组件及连线,显示元数据降级提示,并继续提供目录配置表单.

## 自动验收

在仓库根目录使用安装了 XDL,PyTorch 和 Playwright 的 Python 环境执行.Chromium 路径可通过 `XDL_VIS_CHROMIUM` 指定.

```bash
python -m pytest dashboard/worker/test_workflow_{component_metadata,cli,compiler,validator}.py tests/utils/test_registry.py
pnpm --dir dashboard/frontend run test
pnpm --dir dashboard/frontend run build
(cd dashboard/backend && go test ./...)
(cd dashboard/backend && XDL_DASHBOARD_VISUALIZATION_BROWSER=1 \
  XDL_DASHBOARD_E2E_PYTHON="$(command -v python)" \
  go test ./internal/api -run '^(TestWorkflowComponentsBrowser|TestWorkflowTrainingE2E)$' -count=1 -v)
```

在有可用 CUDA 设备的机器上,为最后一条命令额外设置 `XDL_DASHBOARD_E2E_CUDA=1`,可验收 GPU 0 上的训练与检查点恢复.

| 验收项 | 2026-11-27 结果 |
| --- | --- |
| Python 注册器,组件元数据协议与工作流编译 | 50 项通过.覆盖自定义目录,真实 ResNet18 签名和未安装组件. |
| Go API,队列与工作流预检 | `go test ./...` 通过. |
| 前端 | 83 项测试通过,生产构建通过. |
| Chromium | 通过.使用隔离 Go 服务和真实 Python 子进程验证组件切换,构造签名,输出端口,不可用候选禁用,接口 503 和草稿恢复. |
| CPU 训练端到端 | 通过.验证 `schema-v1` 合成分类,以及 `dag-runtime` 分支图和双层训练步. |
| GPU 训练端到端 | 通过.验证 GPU 0 上的双层训练步和检查点恢复. |

## 部署状态

2026-11-27 重新构建前端与 Go 后端后,使用现有配置重启了 `127.0.0.1:8765` 上的 Dashboard. `GET /api/workflows/components` 返回 HTTP 200 和 35 条组件记录,原有 13 条训练记录仍可读取. Chromium 在该地址验证了 ResNet-18 注册标记,构造默认值 `1000`,表单默认值 `10` 和 `module` 输出端口.
